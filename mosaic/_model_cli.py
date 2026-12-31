"""Command-line presentation for the local model library and execution reports."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from . import models
from ._accelerate import Unsupported
from ._cli_json import json_option
from ._devices import ModelDeviceUnavailable
from ._mace_script import HeadSelectionError, head_metadata
from .checkpoints import _CheckpointError


def register(commands):
    setup = commands.add_parser("setup", help="save your model folder and optional venv locations")
    folders = setup.add_mutually_exclusive_group()
    folders.add_argument("folder", nargs="?", type=Path, help="default model folder")
    folders.add_argument("--model-dir", type=Path, help="same as the folder argument")
    folders.add_argument("--reset-model-dir", action="store_true", help="forget the saved folder")
    setup.add_argument(
        "--env-root",
        action="append",
        default=[],
        type=Path,
        help="trust this venv or its parent for automatic selection (repeatable)",
    )
    setup.add_argument("--reset-envs", action="store_true", help="forget trusted venv locations")
    setup.add_argument(
        "--torch",
        choices=("auto", "cpu", "cu128", "default"),
        help="PyTorch wheels for new environments (default uses pip's index)",
    )
    setup.add_argument("--show", action="store_true", help="show settings without prompting")
    json_option(setup)
    env = commands.add_parser("env", help="find or create an environment for a model")
    env.add_argument("name", help="model ID or family, e.g. mace")
    env.add_argument("--model-dir", type=Path, help="folder for model ID lookup")
    env.add_argument("--create", action="store_true", help="install missing packages in a new venv")
    env.add_argument("--weights", action="store_true", help="include safetensors for bare weights")
    json_option(env)
    group = commands.add_parser("models", help="inspect a local model library without loading it")
    actions = group.add_subparsers(dest="action", required=True)
    for action, help_text in (("list", "scan the library"), ("info", "inspect one ID")):
        sub = actions.add_parser(action, help=help_text, allow_abbrev=False)
        if action == "info":
            sub.add_argument("model_id", help="ID from mosaic models list")
        sub.add_argument(
            "--model-dir", type=Path, help="library location (overrides MOSAIC_MODEL_DIR)"
        )
        json_option(sub)


class Selector(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest)
        if previous is not None and previous != values:
            raise argparse.ArgumentError(self, f"choose only one {option_string} value")
        setattr(namespace, self.dest, values)


def inventory(args):
    root = models.model_directory(args.model_dir)
    if args.action == "list":
        entries = models.discover(root)
        if args.json:
            return {"model_dir": str(root), "entries": [e.as_dict() for e in entries]}
    else:
        entry = models.resolve(args.model_id, model_dir=root)
        if args.json:
            return {"model_dir": str(root), "entry": entry.as_dict()}
        entries = [entry]
    print(f"Model directory: {root}")
    if not entries:
        print("No files found.")
    for e in entries:
        print(f"{e.model_id}  {e.display_name}  [{e.family or '?'} / {e.format or '?'}]")
        print(f"  {e.recognition} | authorization {e.authorization}")
        for path in e.paths:
            print(f"  {path.relative_to(root)}")
        if e.reason:
            print(f"  {e.reason}")
        if e.architecture:
            print(f"  Architecture {e.architecture}")
        if e.family == "mace" and e.metadata.get("heads"):
            print("  Energy heads: " + ", ".join(repr(h) for h in e.metadata["heads"]))
        if args.action == "info":
            if e.missing_dependencies:
                print(f"  Missing in this Python: {', '.join(e.missing_dependencies)}.")
            if e.sha256:
                print(f"  SHA-256 ({e.sha256_kind}): {e.sha256}")
            if e.members:
                print(f"  Members: {', '.join(e.members)}")
            if e.packages:
                print("  " + " | ".join(f"{p} {v or 'missing'}" for p, v in e.packages.items()))
            if e.selection_flags:
                print(f"  Selection options: {' '.join(e.selection_flags)}")
    if any(e.extras for e in entries):
        print("Use 'mosaic env ID' to check the model environment.")
    print("Eligibility unchecked. Use 'mosaic plan CELL --model ID --summary' for a trusted model.")
    print("A scanned digest cannot establish trust. Use --sha256 from a trusted source.")


def report(args, result):
    data = models.execution_report(result)
    data.update(
        device_requested=args.device or "cpu",
        acceleration_requested=args.acceleration or "auto",
        engine_requested=args.engine,
        model_dir=str(models.model_directory(args.model_dir)) if args.model is not None else None,
    )
    if args.cmd == "build":
        data.update(output=str(args.output), diagnostics=result.diagnostics())
    return data


def show_selection(args, result):
    if not args.summary or args.json:
        return
    data = models.execution_report(result)
    identity = args.entry.model_id
    if not identity.startswith("sha256:"):
        identity += f" | SHA-256 {args.entry.sha256}"
    print(f"{identity} | {args.entry.paths[0]}")
    for field, value in data["variant"].items():
        if field == "species_map" and all(k == v for k, v in value.items()):
            value = f"chemical symbols ({len(value)} elements)"
        if value is not None:
            print(f"{field} {value}")
    stage = "Planned" if args.cmd == "plan" else "Executed"
    label = {"specialized_cuda": "specialized CUDA", "ordinary_cuda": "ordinary CUDA", "cpu": "CPU"}
    print(f"{stage} on {label.get(data['execution_kind'], 'unrecorded device')}")
    memory = data["memory"]
    if "estimate_bytes" in memory:
        print(f"CUDA workspace estimate {memory['estimate_bytes']:,} bytes")


def _error(exc, command):
    code = "invalid_argument"
    hint = f"See 'mosaic {command} --help'."
    if isinstance(exc, HeadSelectionError):
        return {
            "code": code,
            "message": str(exc),
            "hint": "Select one of these MACE energy heads with --head.",
            **head_metadata(exc.heads),
        }
    if isinstance(exc, models.SelectionError):
        code, hint = exc.code, "Check the directory and IDs with 'mosaic models list'."
    elif isinstance(exc, ModelDeviceUnavailable):
        code, hint = "device_unavailable", "Run 'mosaic devices' or choose --device cpu."
    elif isinstance(exc, ImportError):
        code, hint = "missing_dependency", "Check 'mosaic backends' and install the required extra."
    elif isinstance(exc, FileExistsError):
        code, hint = "output_exists", "Choose a new output path."
    elif isinstance(exc, FileNotFoundError):
        code, hint = (
            "path_not_found",
            "Check input paths, the model directory and output directory.",
        )
    elif isinstance(exc, MemoryError):
        code, hint = "memory_limit", "Check 'mosaic plan' and the requested memory limits."
    elif isinstance(exc, Unsupported):
        code, hint = (
            "ineligible",
            "Review the request or use --acceleration auto to allow fallback.",
        )
    elif isinstance(exc, (BadZipFile, EOFError)):
        code, hint = "invalid_archive", "Verify the archive and its source."
    elif isinstance(exc, OSError):
        code, hint = "io_error", "Check paths and permissions."
    elif isinstance(exc, _CheckpointError):
        code = exc.code
        hint = {
            "model_changed": "Scan again and verify the selected file.",
            "digest_mismatch": "Verify the file with the trusted model provider.",
            "authorization_required": "Supply an independently trusted --sha256.",
            "architecture_required": "Obtain the matching architecture from the model provider.",
            "unsupported_format": "Ask the provider for a supported differentiable export.",
        }[code]
        if "--template-sha256" in str(exc) and code in (
            "authorization_required",
            "digest_mismatch",
        ):
            hint = "Obtain --template-sha256 separately from the template provider."
    elif not isinstance(exc, (argparse.ArgumentError, ValueError, TypeError)):
        code = "execution_error"
    return {"code": code, "message": str(exc) or type(exc).__name__, "hint": hint}
