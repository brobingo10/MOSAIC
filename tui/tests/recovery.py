#!/usr/bin/env python3
"""Test real base-only recovery and simulate a backend crash and cancellation."""

import json
import sys
import tempfile
from pathlib import Path

from smoke import ENTER, ESC, RIGHT, TAB, UP, Session, table


def minimal(binary, program, folder):
    t = Session([binary, "--python", program, "--example", "--no-images"], folder)
    out = folder / "mosaic-results"
    try:
        t.wait("Enter Calculate bands")
        t.press()
        t.wait("Automatic band paths require")
        t.send(ENTER)
        t.wait("Enter Apply")
        t.send(ENTER)
        t.wait("Manual")
        t.send("2")
        t.press()
        t.wait("Switch to CSV only")
        assert not list(out.glob("*.csv"))
        t.send(ENTER)
        t.wait("CSV only.")
        t.press()
        t.wait("Row 1 of 82")
        assert len(table(out / "demo.csv")) == 82 and not list(out.glob("*.svg"))
        t.send("2" + UP + UP + ENTER + "demo" + ENTER + "2")
        t.press()
        t.wait("already exists")
        assert len(table(out / "demo.csv")) == 82
        t.send(ESC)
        t.pump(0.2)
        t.send("3")
        t.wait("Row 1 of 82")
        t.send("q")
        t.pump(0.15)
    finally:
        t.close()
    print("Real minimal install passed manual path, CSV only and collision recovery.")


# This shim never loads weights. Its fourth analysis is deliberately interrupted.
SHIM = """#!/usr/bin/env python3
import json, os, sys, time, signal
from pathlib import Path
cmd = sys.argv[1:]
with Path("calls").open("a") as f: print(json.dumps(cmd), file=f)
if cmd[0] == 'devices':
    gpu=dict(device="cuda:0",name="Test GPU",max_phonon_atoms=85)
    result=dict(status="available",default="cuda:0",cuda=[gpu])
    print(json.dumps(dict(schema="mosaic.cli/1",command="devices",ok=True,result=result,error=None)))
    sys.exit()
if cmd[0] == 'bands':
    count = len([r for r in Path("calls").read_text().splitlines() if json.loads(r)[0]=="bands"])
    print(("notice "*20+"\x1b[31mdiagnostic\\n")*1000,file=sys.stderr)
    if count == 2:
        print("broken response")
        sys.exit(19)
    if count == 3:
        print(Path("refusal").read_text())
        sys.exit(2)
    if count == 4:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path(cmd[cmd.index("-o")+1]).write_text("unfinished")
        Path("pid").write_text(str(os.getpid()))
        print("waiting for cancel",file=sys.stderr,flush=True)
        time.sleep(30)
        sys.exit(3)
program=Path("program").read_text()
os.execv(program,[program,*cmd])
"""


def supervised_child(binary, program, folder):
    wrapper = folder / "test backend"
    wrapper.write_text(SHIM)
    wrapper.chmod(0o700)
    (folder / "program").write_text(str(program))
    refusal = Path(__file__).parent / "fixtures" / "cuda-budget-error.json"
    (folder / "refusal").write_bytes(refusal.read_bytes())
    out = folder / "new results"
    path = folder / "single q 123? | ; test.npz"
    path.write_bytes((folder / "mosaic-results/demo.npz").read_bytes())
    bad = folder / "bad.npz"
    bad.write_text("invalid")
    t = Session([binary, "--mosaic", wrapper, "--output-dir", out, "--no-images"], folder)

    def calls():
        return [json.loads(line) for line in (folder / "calls").read_text().splitlines()]

    try:
        t.wait("Choose an IFC file")
        assert not (folder / "calls").exists()
        t.send("o" + str(bad) + ENTER)
        t.wait("could not read")
        t.send(ESC)
        t.pump(0.2)
        t.send("o\033[200~" + str(path) + "\033[201~" + ENTER + ENTER + ENTER)
        t.wait("Enter Calculate bands")
        assert not any(c[0] in ("bands", "phonons") for c in calls())
        t.wait("cuda:0 · Test GPU")
        t.send(TAB + TAB + "\033[B\033[B" + RIGHT + "2")
        t.wait("CPU")
        t.press()
        t.wait("Row 1 of 287")
        t.send("l")
        t.wait("diagnostic")
        t.send(ESC)
        t.pump(0.2)
        t.send("g42" + ENTER)
        t.wait("Jump from X to Y")
        n = len(calls())
        t.send("f")
        t.wait("File paths")
        t.send(ESC)
        t.pump(0.2)
        assert len(calls()) == n
        t.send("2")
        t.press()
        t.wait("status 19")
        t.send(ESC)
        t.pump(0.2)
        t.send("3")
        t.wait("Row 42 of 287")
        t.send("2" + TAB + TAB + "\033[B\033[B" + RIGHT + RIGHT + "2")
        t.wait("cuda:0")
        t.press()
        t.wait("MOSAIC could not use cuda:0")
        t.send("l")
        t.wait("MOSAIC log")
        t.send("\033[F")
        t.wait("--workspace-bytes")
        t.send(ESC)
        t.pump(0.2)
        t.send(ESC)
        t.pump(0.2)
        assert len([c for c in calls() if c[0] == "bands"]) == 3
        t.send("2")
        t.press()
        t.wait("waiting for cancel")
        t.send("c")
        t.wait("Keep running")
        t.send(ESC)
        t.pump(0.2)
        t.send("c" + RIGHT + ENTER)
        t.wait("Cancelling")
        t.wait("Cancelled calculation")
        assert not Path("/proc", (folder / "pid").read_text()).exists()
        assert len(list(out.glob("*.csv"))) == len(list(out.glob("*.svg"))) == 1
        assert not list(out.glob(".mosaic-*"))
        t.send("3")
        t.wait("Row 42 of 287")
        t.wait("Previous result")
        t.send("1o" + str(folder / "mosaic-results/demo.npz") + ENTER)
        t.wait("Enter Calculate bands")
        t.send("3")
        t.wait("Use this IFC file")
        t.send("p")
        t.wait("Enter Calculate bands")
        assert "123?" in t.content()
        assert not any(c[0] in ("models", "plan", "build") for c in calls())
        t.send("q")
        t.pump(0.15)
    finally:
        t.close()
    print(
        "Passed bad IFC, paste, held Enter, stderr flood, failed child, CUDA refusal, cancellation and previous result."
    )


if __name__ == "__main__":
    binary, base, plots = [Path(p).absolute() for p in sys.argv[1:]]
    with tempfile.TemporaryDirectory(prefix="recovery ") as root:
        minimal(binary, base, Path(root))
        supervised_child(binary, plots, Path(root))
