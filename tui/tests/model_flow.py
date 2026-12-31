#!/usr/bin/env python3
"""Replay released plan/build responses in a PTY. No weights or hardware required."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from smoke import DOWN, ENTER, ESC, LEFT, RIGHT, TAB, UP, Session

REPLAY = r"""#!/usr/bin/env python3
from pathlib import Path
import json,sys,time
f = Path(Path("fixtures").read_text())
cmd = sys.argv[1:]
with open("calls","a") as stream:
    print(json.dumps(cmd),file=stream)
if cmd[0]=="--version":
    print(Path("version").read_text())
    exit()
if cmd[0]=="devices":
    assert cmd==["devices","--json"]
    gpu=dict(device="cuda:0", name="Laptop GPU",max_phonon_atoms=85)
    result=dict(status="available",default="cuda:0",cuda=[gpu])
    print(json.dumps(dict(schema="mosaic.cli/1",command="devices",result=result,ok=True,error=None)))
    exit()
name = {"plan":"cuda-plan", "build":"cuda-build"}.get(cmd[0], "-".join(cmd[:2]))
doc=json.loads((f/(name+".json")).read_text())
r=doc["result"]
if cmd[0]=="models":
    m=(r["entries"][0] if cmd[1]=="list" else r["entry"])
    if Path("missing").exists():
        m.update(runtime="missing",missing_dependencies=["mace-torch"])
    if Path("private").exists():
        m.update(authorization="required",recognition="recognized",
                 model_id="sha256:"+m["sha256"],display_name="my local fit",
                 metadata={"heads":["pre-training","Default"]})
    if Path("changed").exists():
        m.update(sha256="a"*64)
else:
    assert cmd[cmd.index("--device")+1]=="cuda:0"
    if Path("private").exists():
        r["model_id"]="sha256:"+r["sha256"]
        assert [s for s in cmd if s.startswith("--head=")]==["--head=Default"]
        r["variant"]={"head":"Default"}
        r.update(planned_engine="product", execution_kind="ordinary_cuda",
                 acceleration_status="fallback", fallback_reason="requires a single-head fit")
        assert cmd[cmd.index("--sha256")+1]==r["sha256"]
        assert cmd[cmd.index("--model")+1]==r["model_id"]
    assert "--trust-checkpoint" not in cmd
    if not Path("private").exists():
        if cmd[0]=="plan":
            r.update(optimization="Signed symmetry",symmetry_method="signed-joint-links")
        else:
            r.update(optimization="Split derivatives",edge_derivatives="torch-cuda")
    if cmd[0]=="build":
        Path(cmd[2]).write_text("fixture placeholder")
        r["output"]=cmd[2]
print(json.dumps(doc))
"""


def replay(binary, d):
    program = d / "mosaic"
    program.write_text(REPLAY)
    program.chmod(0o700)
    (d / "version").write_text(subprocess.check_output([binary, "--version"], text=True).split()[1])
    (d / "fixtures").write_text(str(Path(__file__).absolute().parent / "fixtures"))
    cell = d / "one cell"
    cell.write_text("original structure")

    def calls():
        return [json.loads(line) for line in (d / "calls").read_text().splitlines()]

    def count(action):
        return sum(c[0] == action for c in calls())

    t = Session([binary, "--mosaic", program, "--structure", cell, "--model-dir", d], d, 112, 34)
    try:
        (d / "missing").touch()
        t.wait("Enter Scan model folder")
        t.send(ENTER)
        t.wait("Enter Choose model")
        assert "Rescan folder" in t.content() and count("plan") == 0
        t.send(ENTER)
        t.wait("Model runtime missing")
        (d / "missing").unlink()
        (d / "private").touch()
        t.send(ESC)
        t.pump(0.25)
        t.send("r")
        t.wait("my local fit")
        t.wait("Local file")
        assert "SHA-256" not in t.content()
        n = len(calls())
        t.send(ENTER)
        t.wait("Build settings")
        t.wait("Select a head")
        assert "Energy head" in t.content() and "Model default" not in t.content()
        t.send(TAB + ENTER + RIGHT)
        t.wait("pre-training")
        t.send(RIGHT + TAB)
        t.wait("Enter Load model and plan")
        assert "Default" in t.content()
        assert "Trusted pin" not in t.content() and "SHA-256" not in t.content()
        assert len(calls()) == n
        (d / "changed").touch()
        t.press()
        t.wait("Model changed")
        assert count("plan") == 0
        (d / "changed").unlink()
        t.send(ESC)
        t.pump(0.25)
        t.send("r")
        t.wait("Enter Choose model")
        t.send(ENTER)
        t.wait("Enter Load model and plan")
        t.wait("cuda:0 · Laptop GPU")
        t.send(TAB + DOWN + RIGHT)
        t.wait("CPU")
        assert "cuda:1" not in t.content()
        t.send(RIGHT + TAB)
        t.wait("cuda:0 · Laptop GPU")
        t.press()
        t.wait("Enter Build IFCs")
        assert count("plan") == 1 and count("build") == 0
        assert "Default" in t.content()
        assert "PyTorch on GPU" in t.content() and "Optimization skipped" in t.content()
        assert "Fallback" not in t.content()
        t.send("b" + UP + LEFT)
        t.wait("Build settings changed")
        assert "pre-training" in t.content() and count("plan") == 1
        t.send(RIGHT + TAB + ENTER)
        t.wait("Enter Build IFCs")
        assert "Default" in t.content() and count("plan") == 2
        (d / "changed").touch()
        t.press()
        t.wait("Model changed")
        assert count("build") == 0
        (d / "changed").unlink()
        (d / "private").unlink()
        t.send(ESC)
        t.pump(0.25)
        t.send("r")
        t.wait("Enter Choose model")
        n = len(calls())
        t.send("/omat" + ENTER + ENTER * 4)
        t.wait("Enter Load model and plan")
        assert len(calls()) == n
        t.wait("cuda:0 · Laptop GPU")
        t.press()
        t.wait("Enter Build IFCs")
        assert "gpu-mace" in t.content() and "137.6 MiB" in t.content()
        assert "Specialized CUDA" in t.content()
        t.send(ENTER * 5)
        t.pump(0.2)
        assert count("build") == 0
        t.send("b" + RIGHT)
        t.wait("Build settings changed")
        t.send(LEFT + TAB + ENTER)
        t.wait("Enter Build IFCs")
        cell.write_text("new structure")
        t.press()
        t.wait("Structure changed")
        assert count("build") == 0
        t.send(ESC)
        t.pump(0.2)
        t.send(TAB + ENTER)
        t.wait("Enter Build IFCs")
        (d / "changed").touch()
        t.press()
        t.wait("Model changed")
        assert count("build") == 0
        (d / "changed").unlink()
        t.send(ESC)
        t.pump(0.2)
        t.send("r")
        t.wait("Enter Choose model")
        t.send(ENTER)
        t.wait("Enter Load model and plan")
        t.press()
        t.wait("Enter Build IFCs")
        t.wait("Signed symmetry")
        t.press()
        t.wait("IFC file saved")
        t.wait("Split derivatives")
        assert "Actual engine" in t.content() and "gpu-mace" in t.content()
        assert "Signed symmetry" not in t.content(), t.content()
        last = [c for c in calls() if c[0] in ("plan", "build")][-2:]
        assert last[0][2:] == last[1][3:] and count("build") == 1
        t.send(ENTER)
        t.wait("Enter Calculate bands")
        assert "Build device cuda:0" in t.content() and "cuda:0 · Laptop GPU" in t.content()
        assert count("bands") == count("phonons") == 0
        t.send("q")
        t.pump(0.15)
    finally:
        t.close()
    print(
        "Fixture flow passed local loading, identity changes and single-GPU plan, build and analysis defaults."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="model test ") as root:
        replay(Path(sys.argv[1]).absolute(), Path(root))
