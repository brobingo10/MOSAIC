"""Install this checkout or a local MOSAIC wheel and set the default model folder."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel", type=Path, help="install this local wheel instead of the checkout"
    )
    parser.add_argument("folder", nargs="?", type=Path, help="model folder (prompt if omitted)")
    parser.add_argument("--env-root", action="append", default=[], help="trusted venv folder")
    parser.add_argument("--torch", choices=("auto", "cpu", "cu128", "default"))
    args = parser.parse_args()
    target = args.wheel.resolve(strict=True) if args.wheel else Path(__file__).resolve().parent
    folder = args.folder
    if folder is None:
        if not sys.stdin.isatty():
            parser.error("pass a model folder when installing noninteractively")
        folder = input("Default model folder [use current default] ").strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", str(target)], check=True)
    setup = [sys.executable, "-P", "-m", "mosaic", "setup", "--show"]
    if folder:
        setup.extend(["--model-dir", str(folder)])
    for root in args.env_root:
        setup.extend(["--env-root", root])
    if args.torch:
        setup.extend(["--torch", args.torch])
    subprocess.run(setup, check=True)


if __name__ == "__main__":
    main()
