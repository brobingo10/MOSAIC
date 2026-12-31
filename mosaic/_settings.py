"""User choices shared by every MOSAIC installation on this account."""

import json
import os
import sys
import tempfile
from pathlib import Path


def config_file():
    home = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(home).expanduser() / "mosaic" / "config.json"


def data_dir():
    home = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(home).expanduser().absolute() / "mosaic"


def read():
    path = config_file()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise ValueError(f"Cannot read MOSAIC settings in {path}. Check the JSON.") from exc
    if isinstance(value, dict):
        roots = value.get("env_roots", [])
        folder = value.get("model_dir")
        if (
            isinstance(roots, list)
            and all(isinstance(p, str) and Path(p).is_absolute() for p in roots)
            and ("model_dir" not in value or isinstance(folder, str) and Path(folder).is_absolute())
            and value.get("torch", "auto") in ("auto", "cpu", "cu128", "default")
        ):
            return value
    raise ValueError(f"Invalid MOSAIC settings in {path}. Check the paths and PyTorch choice.")


def _save(settings):
    path = config_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(settings, tmp, indent=2)
            tmp.write("\n")
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def setup(args):
    from .models import model_directory

    settings = read()
    folder = args.folder or args.model_dir
    update = args.reset_model_dir or args.env_root or args.reset_envs or args.torch
    if not (folder or update or args.show or args.json) and sys.stdin.isatty():
        current = settings.get("model_dir") or str(model_directory())
        try:
            folder = input(f"Default model folder [{current}] ").strip() or current
        except EOFError as exc:
            raise ValueError("Supply a folder with mosaic setup PATH.") from exc
    roots = [] if args.reset_envs else list(settings.get("env_roots", []))
    for root in args.env_root:
        root = root.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"Expected a virtual environment or its parent at {root}")
        if str(root) not in roots:
            roots.append(str(root))
    if args.reset_envs or args.env_root:
        settings["env_roots"] = roots
    if args.torch:
        settings["torch"] = args.torch
    if args.reset_model_dir:
        settings.pop("model_dir", None)
    if folder:
        directory = Path(folder).expanduser().resolve()
        if not directory.is_dir():
            directory.mkdir(parents=True, exist_ok=True)
        settings["model_dir"] = str(directory)
    if folder or update:
        _save(settings)
    result = {
        "config": str(config_file()),
        "model_dir": str(model_directory()),
        "saved_model_dir": settings.get("model_dir"),
        "env_roots": roots,
        "torch": settings.get("torch", "auto"),
    }
    if args.json:
        return result
    print(f"Model folder   {result['model_dir']}")
    if settings.get("model_dir") and result["model_dir"] != settings["model_dir"]:
        print(f"Saved default  {settings['model_dir']} (overridden by MOSAIC_MODEL_DIR)")
    for root in roots:
        print(f"Trusted folder {root}")
    print(f"New PyTorch    {result['torch']}")
    print(f"Settings       {config_file()}")
