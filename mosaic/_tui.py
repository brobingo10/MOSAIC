"""Start the bundled TUI with the interpreter that imported MOSAIC."""

import os
import sys
import sysconfig
from pathlib import Path


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    binary = Path(__file__).with_name("_mosaic_tui")
    if not binary.is_file() and (binary.parents[1] / "tui/Cargo.toml").is_file():
        # Running python -m mosaic tui from a checkout can import this source
        # file even after pip installed the wheel in the current environment.
        binary = Path(sysconfig.get_path("platlib")) / "mosaic" / binary.name
    if not binary.is_file():
        raise SystemExit(
            "This installation has no native MOSAIC TUI. "
            "Use a supported platform wheel or build the POSIX sources with Cargo."
        )

    # Keep the venv path, even when bin/python is a symlink to a shared interpreter.
    # Preserve explicit overrides and a literal file name after '--'.
    options = args[: args.index("--")] if "--" in args else args
    if not any(opt.partition("=")[0] in {"--mosaic", "--python"} for opt in options):
        args[:0] = ["--launcher-python", sys.executable]
    if not os.environ.get("MOSAIC_MODEL_DIR") and not any(
        opt.partition("=")[0] in {"--model-dir", "--help", "-h", "--version", "-V"}
        for opt in options
    ):
        from ._settings import read

        try:
            folder = read().get("model_dir")
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
        else:
            if folder:
                args[:0] = ["--model-dir", folder]
    try:
        # Keep the controlling tty and deliver signals directly to the TUI.
        os.execv(binary, ["mosaic-tui", *args])
    except OSError as exc:
        raise SystemExit(f"Cannot start the installed MOSAIC TUI at {binary}. {exc}") from exc
