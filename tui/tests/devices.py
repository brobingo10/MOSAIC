#!/usr/bin/env python3
"""Exercise environment changes in a real terminal with simulated device inventories."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from smoke import DOWN, ENTER, ESC, LEFT, RIGHT, TAB, Session

BACKEND = r"""#!/usr/bin/env python3
import json
from pathlib import Path
import sys

profile = json.loads(Path(__file__).with_suffix(".json").read_text())
op = sys.argv[1]
if op == "--version":
    print(profile["version"])
elif op == "devices":
    assert sys.argv[2:] == ["--json"]
    if profile["failure"]:
        print("runtime crashed", file=sys.stderr)
        sys.exit(5)
    print(json.dumps(dict(schema="mosaic.cli/1", command="devices",
                          ok=True, result=profile["devices"], error=None)))
elif op == "inspect":
    print(json.dumps({"atoms":4, "metadata":{}}))
else:
    Path("unexpected").write_text(repr(sys.argv))
    sys.exit(7)
"""


def write_program(folder, version, name, count, *, failure=False):
    program = folder / name
    program.write_text(BACKEND)
    program.chmod(0o700)
    gpus = [
        {"device": f"cuda:{i}", "name": f"Research GPU {i}", "max_phonon_atoms": 85}
        for i in range(count)
    ]
    info = {
        "status": "available" if count else "cpu_only",
        "default": "cuda:0" if count else "cpu",
        "cuda": gpus,
        "reason": None if count else "This environment has CPU-only PyTorch.",
        "python": "/lab/env/bin/python",
    }
    program.with_suffix(".json").write_text(
        json.dumps({"version": version, "devices": info, "failure": failure})
    )
    return program


def check(binary, folder):
    version = subprocess.check_output([binary, "--version"], text=True).split()[1]
    cpu = write_program(folder, version, "cpu", 0)
    single = write_program(folder, version, "single", 1)
    dual = write_program(folder, version, "dual", 2)
    broken = write_program(folder, version, "failed", 0, failure=True)
    old = write_program(folder, "0.7.5", "legacy", 0)
    previous = write_program(folder, "0.7.5+local.2", "previous", 1)
    viewer = write_program(folder, "0.7.5+local.3", "viewer", 1)
    optimized = write_program(folder, "0.7.5+local.4", "optimized", 1)
    stable = write_program(folder, "0.7.6", "stable", 1)
    released = write_program(folder, "1.0.0", "released", 1)
    local_heads = write_program(folder, "1.0.0+local.1", "local_heads", 1)
    archive = folder / "example.npz"
    archive.write_bytes(b"unused by the simulator")
    t = Session([binary, "--mosaic", cpu, archive, "--no-images"], folder)

    def switch(program, label):
        t.send("e")
        t.wait("Enter Apply")
        t.send(str(program) + ENTER)
        t.wait("Environment changed")
        t.wait(label)

    try:
        t.wait("Enter Calculate bands")
        t.wait("CPU · CPU-only PyTorch")
        t.send(TAB + TAB + DOWN + DOWN)
        t.wait("Enter View device details")
        t.send(RIGHT)
        t.wait("Only CPU is available")
        assert "cuda:" not in t.content()
        t.press()
        t.wait("Device details")
        t.wait("/lab/env/bin/python")
        switch(previous, "cuda:0 · Research GPU 0")
        switch(viewer, "cuda:0 · Research GPU 0")
        switch(optimized, "cuda:0 · Research GPU 0")
        switch(stable, "cuda:0 · Research GPU 0")
        switch(released, "cuda:0 · Research GPU 0")
        switch(local_heads, "cuda:0 · Research GPU 0")
        switch(dual, "cuda:0 · Research GPU 0")
        t.send(RIGHT)
        t.wait("cuda:1 · Research GPU 1")
        switch(single, "cuda:0 · Research GPU 0")
        for label in ("CPU", "auto · workload dependent", "cuda:0 · Research GPU 0"):
            t.send(RIGHT)
            t.wait(label)
            assert "cuda:1" not in t.content()
        t.send(LEFT)
        t.wait("auto · workload dependent")
        switch(broken, "CPU · device check failed")
        assert "cuda:" not in t.content()
        t.press()
        t.wait("Device check failed")
        t.send(ESC)
        t.pump(0.2)
        switch(old, "CPU · manual entry")
        t.press()
        t.wait("Enter Apply")
        t.send("cuda:-1" + ENTER)
        t.wait("Enter cpu or a CUDA device")
        t.send("\x15cuda:3" + ENTER)
        t.wait("cuda:3 · manual entry")
        switch(cpu, "CPU · CPU-only PyTorch")
        assert "cuda:" not in t.content()
        assert not (folder / "unexpected").exists()
        t.send("q")
        t.pump(0.3)
    finally:
        t.close()
    print("Device switching passed for zero, one, two, a failed probe and an older CLI.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mosaic devices ") as root:
        check(Path(sys.argv[1]).absolute(), Path(root))
