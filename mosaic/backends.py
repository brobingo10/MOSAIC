"""Lazy construction and planning for trained models. The solver needs only NumPy."""

import hashlib
import json
import os
from collections.abc import Mapping
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

from .checkpoints import _choose, _snapshot, _unwrap, identify
from .ifc import Backend, Crystal

_CLASSES = {
    "tace": "TACE",
    "mace": "MACE",
    "nequip": "NequIP",
    "sevennet": "SevenNet",
    "chgnet": "CHGNet",
    "mattersim": "MatterSim",
    "tece": "TECE",
    "prophet": "Prophet",
    "schnet": "SchNet",
    "graph": "GraphModel",
}
BACKENDS = tuple(_CLASSES)
ENGINES = ("auto", "projected", "grouped", "graph", "edge", "product", "fields")


def _environment(name):
    if name != "auto":
        key = name.upper() + "_CHECKPOINT"
        if not os.getenv(key):
            raise ValueError(f"provide a checkpoint or set {key}")
        return os.environ[key]
    if os.getenv("MOSAIC_CHECKPOINT"):
        return os.environ["MOSAIC_CHECKPOINT"]
    paths = {os.getenv(b.upper() + "_CHECKPOINT") for b in BACKENDS} - {None, ""}
    if len(paths) == 1:
        return paths.pop()
    raise ValueError("provide a model, checkpoint or set MOSAIC_CHECKPOINT for automatic loading")


def _plan_backend():
    """Retain the weight-free TACE plan only when it is unambiguous."""
    if os.getenv("MOSAIC_CHECKPOINT") or any(
        os.getenv(b.upper() + "_CHECKPOINT") for b in BACKENDS if b != "tace"
    ):
        return "auto"
    return "tace"


def _check_options(name, options):
    if name not in (*BACKENDS, "auto"):
        raise ValueError(f"unknown backend {name!r}, choose from {BACKENDS} or auto")
    if "mace_fast" in options and type(options["mace_fast"]) is not bool:
        raise ValueError("mace_fast must be a boolean")
    if options.get("engine", "auto") not in ENGINES:
        raise ValueError(f"unknown engine, choose from {ENGINES}")
    if name == "auto":
        return
    if "spec" in options and name != "graph":
        raise ValueError("spec requires the graph backend")
    for option, family in (
        ("head", "mace"),
        ("mace_fast", "mace"),
        ("modal", "sevennet"),
        ("model_key", "nequip"),
        ("species_map", "nequip"),
        ("convention", "tace"),
    ):
        if option in options and name != family:
            raise ValueError(f"{option} requires the {family} backend")
    if name == "tace" and "row_batch" in options:
        raise ValueError("row_batch is unavailable for TACE")


def _construct(name, source, options):
    _check_options(name, options)
    if name == "tace" and options.pop("engine", "auto") != "auto":
        raise ValueError("TACE uses its dedicated engine")
    try:
        cls = getattr(import_module(f".{name}", __package__), _CLASSES[name])
        return cls(source, **options)
    except (ImportError, ModuleNotFoundError) as exc:
        extra = "tace" if name == "tece" else name
        raise ImportError(
            f"{name} requires the appropriate mosaic-ifc[{extra}] environment. {exc}"
        ) from exc


def load_backend(
    name: str = "auto",
    checkpoint=None,
    *,
    model=None,
    device="cpu",
    tile=256,
    template=None,
    config=None,
    sha256=None,
    trust_checkpoint=False,
    **options,
) -> Backend:
    """Identify, authorize and load a local model for repeated calculations.

    With no backend name, inspect file contents or the live model and choose
    an engine automatically. Naming a v0.5.1 backend retains its defaults
    unless engine="auto" is requested. Bare fitted tensors require the
    original native module as template= or a supported constructor config.
    A template is copied, never mutated. Only load files you trust.
    """
    if isinstance(name, Mapping):
        if checkpoint is not None:
            raise ValueError("provide only one checkpoint")
        name, checkpoint = "auto", name
    elif not isinstance(name, (str, os.PathLike)):
        if model is not None:
            raise ValueError("provide only one model")
        name, model = "auto", name
    if isinstance(name, os.PathLike) or (
        isinstance(name, str)
        and name not in (*BACKENDS, "auto")
        and Path(name).expanduser().exists()
    ):
        if checkpoint is not None:
            raise ValueError("provide only one checkpoint")
        name, checkpoint = "auto", name
    _check_options(name, options)
    if name == "auto" and "spec" in options:
        name = "graph"
    options.update(device=device, tile=tile)
    if name not in ("mace", "sevennet", "nequip", "tace"):
        options.setdefault("engine", "auto")
    if model is not None:
        if name == "tace":
            raise ValueError("TACE requires the pinned checkpoint")
        if checkpoint is not None or config is not None or template is not None:
            raise ValueError("supply either model or checkpoint with its architecture")
        from torch.nn import Module

        if not isinstance(model, Module):
            raise TypeError("model must be the native PyTorch module with its trained weights")
        if sha256 is not None or trust_checkpoint is not False:
            raise ValueError("sha256 and trust_checkpoint apply only to files")
        model = _unwrap(model)
        if name == "auto":
            name = _choose(identify(model=model))
        return _construct(name, model, options)

    if template is not None:
        from torch.nn import Module

        if config is not None or not isinstance(template, Module):
            raise ValueError("template must be a native PyTorch module without a separate config")
        template = _unwrap(template)
        if name == "auto":
            name = _choose(identify(model=template))
    if config is not None and not isinstance(config, dict):
        config = json.loads(Path(config).expanduser().read_text())
    if config is not None and (not isinstance(config, dict) or not config):
        raise ValueError("config must be a nonempty constructor mapping or JSON object")
    if checkpoint is None:
        checkpoint = _environment(name)
    if isinstance(checkpoint, Mapping):
        if sha256 is not None or trust_checkpoint is not False:
            raise ValueError("sha256 and trust_checkpoint apply only to files")
        from ._weights import memory_state

        info = identify(checkpoint)
        context = nullcontext(
            memory_state(checkpoint, _choose(info) if name == "auto" else name, info)
        )
    else:
        context = _snapshot(checkpoint, name, sha256=sha256, trust_checkpoint=trust_checkpoint)
    with context as file:
        if file.backend == "tace" and (
            config is not None or template is not None or trust_checkpoint
        ):
            raise ValueError("TACE requires the pinned checkpoint and its original configuration")
        file.template = template
        if config is not None:
            if file.config is not None:
                raise ValueError("multiple architecture configurations supplied")
            file.config = config
            raw = json.dumps(config, sort_keys=True, allow_nan=False).encode()
            file.conversion["config_sha256"] = hashlib.sha256(raw).hexdigest()
        if file.backend == "auto":
            # Only full, explicitly authorized modules can reach this
            # branch. Resolve a class-level declaration after loading once.
            from torch.nn import Module

            from ._trained import model_source
            from ._weights import unpack

            with model_source(file, "auto", sha256=None, trust_checkpoint=False):
                payload = unpack(file)
                if not isinstance(payload, Module):
                    raise TypeError("cannot identify the stored model")
                file.backend = _choose(identify(model=payload))
                if file.backend == "tace":
                    raise ValueError("TACE requires the pinned checkpoint")
                file.module = payload
        return _construct(file.backend, file, options)


def _resolve(backend, options):
    """Keep prebuilt adapters intact. Resolve the same inputs for every entry point."""
    if not callable(getattr(backend, "build", None)) and (
        isinstance(backend, (str, os.PathLike, Mapping))
        or callable(getattr(backend, "state_dict", None))
    ):
        return load_backend(backend, **options)
    if options:
        raise ValueError("pass model options only when loading a backend")
    return backend


def plan(atoms, backend=None, **options):
    """Count the image supports before building IFCs. Accept a name or loaded model."""
    crystal = atoms if isinstance(atoms, Crystal) else Crystal.from_ase(atoms)
    if backend is None:
        backend = "auto" if "checkpoint" in options or "model" in options else _plan_backend()
    if isinstance(backend, str) and backend == "tace" and not options:
        # The pinned graph specification is known without importing torch.
        from .tace import plan as tace_plan

        return tace_plan(crystal)
    backend = _resolve(backend, options)
    if not hasattr(backend, "plan"):
        raise ValueError("this backend does not provide a support plan")
    return backend.plan(crystal)
