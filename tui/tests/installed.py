#!/usr/bin/env python3
"""Check the installed launchers from outside the environment, with a conflicting PATH."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from smoke import Session, table


def check(env, folder, reference):
    scripts = env.absolute() / "bin"
    fake = folder / "mosaic"
    fake.write_text("#!/bin/sh\necho wrong >> picked-wrong-environment\nexit 68\n")
    fake.chmod(0o755)
    # The native program must start the intended module even in a user's data directory.
    (folder / "mosaic.py").write_text("raise RuntimeError('wrong module in working directory')\n")
    commands = [
        [scripts / "mosaic", "tui"],
        [scripts / "mosaic-tui"],
        [scripts / "python", "-P", "-m", "mosaic", "tui"],
    ]
    version = subprocess.check_output([scripts / "mosaic", "--version"], text=True).strip()
    tui_version = subprocess.check_output([scripts / "mosaic-tui", "--version"], text=True)
    assert tui_version.strip() == f"mosaic-tui {version}"
    with patch.dict(os.environ, PATH=str(folder), VIRTUAL_ENV=str(folder)):
        os.environ.pop("PYTHONPATH", None)
        for i, cmd in enumerate(commands):
            out = folder / f"saved {i}"
            help_text = subprocess.check_output([*cmd, "--help"], cwd=folder, text=True)
            assert "--example" in help_text and "--python" in help_text
            t = Session([*cmd, "--no-images", "--example", "--output-dir", out], folder, 112, 34)
            try:
                t.wait("Enter Calculate bands")
                assert f"v{version}" in t.content()
                assert (out / "demo.npz").is_file()
                if i == 0:
                    t.press()
                    t.wait("Row 1 of 287", timeout=30)
                    assert len(table(out / "demo.csv")) == 287
                    if reference:
                        assert (out / "demo.csv").read_bytes() == reference.read_bytes()
                    assert "<svg" in (out / "demo.svg").read_text()
                t.send("q")
                t.pump(0.3)
            finally:
                t.close()
            saved = folder / "saved 0" / "demo.svg"
            # Reading a plot is native. Even an absent analysis environment works.
            t = Session([*cmd, saved, "--no-images", "--mosaic", folder / "missing"], folder)
            try:
                t.wait("Inline images unavailable")
                t.wait("Save PNG")
                if i == 0:
                    t.send("n")
                    t.wait("PNG saved")
                    assert saved.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
                t.send("q")
                t.pump(0.3)
            finally:
                t.close()
            print("Passed", *cmd)
    assert not (folder / "picked-wrong-environment").exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", type=Path)
    parser.add_argument("--reference", type=Path, help="also compare the CSV byte for byte")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mosaic path test ") as work:
        check(args.environment, Path(work), args.reference)
