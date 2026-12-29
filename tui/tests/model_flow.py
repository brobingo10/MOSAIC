#!/usr/bin/env python3
"""Replay released plan/build responses in a PTY. No weights or hardware required."""
import json
from pathlib import Path
import sys
import tempfile

from smoke import Session, ENTER, RIGHT, ESC, TAB, DOWN

REPLAY = r'''#!/usr/bin/env python3
from pathlib import Path
import json,sys,time
f = Path(Path("fixtures").read_text())
cmd = sys.argv[1:]
with open("calls","a") as stream:
    print(json.dumps(cmd),file=stream)
if cmd[0]=="--version":
    print("0.7.2rc2")
    exit()
name = {"plan":"cuda-plan", "build":"cuda-build"}.get(cmd[0], "-".join(cmd[:2]))
doc=json.loads((f/(name+".json")).read_text())
r=doc["result"]
if cmd[0]=="models":
    m=(r["entries"][0] if cmd[1]=="list" else r["entry"])
    if Path("missing").exists():
        m.update(runtime="missing",missing_dependencies=["mace-torch"])
    if Path("private").exists():
        m.update(authorization="required",recognition="recognized")
    if Path("changed").exists():
        m.update(sha256="a"*64)
else:
    assert cmd[cmd.index("--device")+1]=="cuda:0"
    if cmd[0]=="build":
        Path(cmd[2]).write_text("fixture placeholder")
        r["output"]=cmd[2]
print(json.dumps(doc))
'''

def replay(binary, d):
    program = d/"mosaic"
    program.write_text(REPLAY)
    program.chmod(0o700)
    (d/"fixtures").write_text(str(Path(__file__).absolute().parent/"fixtures"))
    cell=d/"one cell"
    cell.write_text("original structure")
    def calls():
        return [json.loads(line) for line in (d/"calls").read_text().splitlines()]
    def count(action):
        return sum(c[0]==action for c in calls())
    t=Session([binary,"--mosaic",program,"--structure",cell,"--model-dir",d],d,112,34)
    try:
        (d/"missing").touch()
        t.wait("Enter Scan model folder")
        t.send(ENTER)
        t.wait("Enter Choose model")
        t.send(ENTER)
        t.wait("Model runtime missing")
        (d/"missing").unlink()
        (d/"private").touch()
        t.send(ESC)
        t.pump(.25)
        t.send("r")
        t.wait("Independent pin required")
        t.send(ENTER+ENTER)
        t.wait("Enter Apply")
        t.send("b"*64+ENTER)
        t.wait("Enter Load model and plan")
        t.press()
        t.wait("trusted SHA-256 differs")
        assert count("plan")==0
        (d/"private").unlink()
        t.send(ESC)
        t.pump(.25)
        t.send("r")
        t.wait("Enter Choose model")
        n=len(calls())
        t.send("/omat"+ENTER+ENTER*4)
        t.wait("Enter Load model and plan")
        assert len(calls())==n
        t.send(TAB+DOWN+RIGHT+TAB)
        t.wait("cuda:0")
        t.send(ENTER)
        t.wait("Enter Build IFCs")
        assert "gpu-mace" in t.content() and "137.6 MiB" in t.content()
        t.send(ENTER*5)
        t.pump(.2)
        assert count("build")==0
        t.send("b"+RIGHT)
        t.wait("Build settings changed")
        t.send("\033[D"+TAB+ENTER)
        t.wait("Enter Build IFCs")
        cell.write_text("new structure")
        t.press()
        t.wait("Structure changed")
        assert count("build")==0
        t.send(ESC)
        t.pump(.2)
        t.send(TAB+ENTER)
        t.wait("Enter Build IFCs")
        (d/"changed").touch()
        t.press()
        t.wait("Model changed")
        assert count("build")==0
        (d/"changed").unlink()
        t.send(ESC)
        t.pump(.2)
        t.send("r")
        t.wait("Enter Choose model")
        t.send(ENTER)
        t.wait("Enter Load model and plan")
        t.press()
        t.wait("Enter Build IFCs")
        t.press()
        t.wait("IFC file saved")
        assert "Actual engine" in t.content() and "gpu-mace" in t.content()
        last=[c for c in calls() if c[0] in ("plan","build")][-2:]
        assert last[0][2:]==last[1][3:] and count("build")==1
        t.send(ENTER)
        t.wait("Enter Calculate bands")
        assert "Build device cuda:0" in t.content() and "CPU" in t.content()
        assert count("bands")==count("phonons")==0
        t.send("q")
        t.pump(.15)
    finally:
        t.close()
    print("Fixture flow passed runtime, authorization, local filtering, identity changes, CUDA plan, build and CPU draft.")

if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="model test ") as root:
        replay(Path(sys.argv[1]).absolute(),Path(root))
