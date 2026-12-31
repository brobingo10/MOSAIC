"""Lazy construction and planning for trained models. The solver needs only NumPy."""

import hashlib
import json
import os
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path

from ._bundle import read_object
from ._devices import check_model_device, device_info
from ._registry import ACCELERATION, ADAPTERS, BACKENDS, ENGINES, OPTION_OWNER
from .checkpoints import _CheckpointError, _choose, _legacy_weights, _snapshot, _unwrap, identify
from .ifc import Backend, IFCs, _as_crystal


def _environment(name):
    if name != "auto":
        key = name.upper() + "_CHECKPOINT"
        if not os.getenv(key):
            raise ValueError(f"provide checkpoint=PATH (CLI --checkpoint PATH) or set {key}")
        return os.environ[key]
    if os.getenv("MOSAIC_CHECKPOINT"):
        return os.environ["MOSAIC_CHECKPOINT"]
    paths = {os.getenv(b.upper() + "_CHECKPOINT") for b in BACKENDS} - {None, ""}
    if len(paths) == 1:
        return paths.pop()
    detail = "Multiple family checkpoint paths are set. " if paths else ""
    raise ValueError(
        detail + "Provide checkpoint=PATH (CLI --checkpoint PATH), a live model=, "
        "or set MOSAIC_CHECKPOINT to one file."
    )


def _plan_backend():
    """Retain the weight-free TACE plan only when it is unambiguous."""
    if os.getenv("MOSAIC_CHECKPOINT") or any(
        os.getenv(b.upper() + "_CHECKPOINT") for b in BACKENDS if b != "tace"
    ):
        return "auto"
    return "tace"


def _check_options(name, options):
    if name not in (*BACKENDS, "auto"):
        raise ValueError(
            f"unknown backend {name!r}. Run 'mosaic backends' for choices or use "
            "checkpoint=PATH for a model file."
        )
    if "mace_fast" in options and type(options["mace_fast"]) is not bool:
        raise ValueError("mace_fast must be a boolean")
    if options.get("engine", "auto") not in ENGINES:
        raise ValueError(f"unknown engine, choose from {ENGINES}")
    if name == "auto":
        return
    for option, family in OPTION_OWNER.items():
        if option in options and name != family:
            raise ValueError(f"{option} requires the {family} backend")
    if name == "tace" and "row_batch" in options:
        raise ValueError("row_batch is unavailable for TACE")


def _construct(name, source, options):
    _check_options(name, options)
    if name == "tace" and options.pop("engine", "auto") != "auto":
        raise ValueError("TACE uses its dedicated engine")
    try:
        cls = getattr(import_module(f".{name}", __package__), ADAPTERS[name].class_name)
        if options["device"] == "auto":
            options["device"] = device_info()["default"]
        elif str(options["device"]).startswith("cuda"):
            import torch

            options["device"] = check_model_device(torch, options["device"])
        return cls(source, **options)
    except ImportError as exc:
        extra = ADAPTERS[name].extra or name
        if "safetensors" in str(exc):
            extra += ",weights"
        manual = (
            " The prophet extra also needs the pinned prophet-mlip source in the README."
            if name == "prophet"
            else ""
        )
        raise ImportError(
            f"Cannot load {name} ({exc}). In a fresh Python 3.12 environment, install "
            f"'mosaic-ifc[{extra}]' or run python -m pip install '.[{extra}]' at the source root. "
            f"See the README for CPU PyTorch setup.{manual}"
        ) from exc


def _normalize(name, checkpoint, model):
    """Resolve the positional name, path, state dictionary or native module."""
    if isinstance(name, (Mapping, os.PathLike)) or (
        isinstance(name, str)
        and name not in (*BACKENDS, "auto")
        and (Path(name).expanduser().exists() or "/" in name or Path(name).suffix)
    ):
        if checkpoint is not None:
            raise ValueError("provide only one checkpoint")
        return "auto", name, model
    if not isinstance(name, str):
        if model is not None:
            raise ValueError("provide only one model")
        return "auto", checkpoint, name
    return name, checkpoint, model


def _checkpoint(name, checkpoint, sha256, trust_checkpoint):
    """Keep the private snapshot alive until the adapter has consumed it."""
    if checkpoint is None:
        checkpoint = _environment(name)
    if isinstance(checkpoint, Mapping):
        if sha256 is not None or trust_checkpoint is not False:
            raise ValueError("sha256 and trust_checkpoint apply only to files")
        from ._weights import memory_state

        info = identify(checkpoint)
        return nullcontext(
            memory_state(checkpoint, _choose(info) if name == "auto" else name, info)
        )
    return _snapshot(checkpoint, name, sha256=sha256, trust_checkpoint=trust_checkpoint)


@contextmanager
def _source(name, checkpoint, model, template, config, sha256, trust_checkpoint):
    """Resolve the family and attach any external architecture before construction."""
    if model is not None:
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
        if name == "tace" and identify(model=model)["backend"] != "tace":
            raise ValueError("expected a native TACE TensorModel without SO(2) attention")
        yield name, model
        return

    if template is not None:
        from torch.nn import Module

        if config is not None or not isinstance(template, Module):
            raise ValueError("template must be a native PyTorch module without a separate config")
        template = _unwrap(template)
        if name == "auto":
            name = _choose(identify(model=template))
    if config is not None and not isinstance(config, dict):
        config = read_object(Path(config).expanduser())
    if config is not None and (not isinstance(config, dict) or not config):
        raise ValueError("config must be a nonempty constructor mapping or JSON object")
    with _checkpoint(name, checkpoint, sha256, trust_checkpoint) as file:
        # Authorization and identity checks take precedence. For a known
        # incomplete fit, give the same remedy even without the ML runtime.
        if file.info.get("architecture") == "unsupported":
            raise _CheckpointError("unsupported_format", file.info["reason"])
        if file.info.get("architecture") == "required" and (
            (config is None and template is None and file.config is None)
            or (_legacy_weights(file.info) and not hasattr(template, "_mosaic_legacy"))
        ):
            raise _CheckpointError("architecture_required", file.info["reason"])
        file.template = template
        if config is not None:
            if file.config is not None:
                raise ValueError("multiple architecture configurations supplied")
            file.config = config
            raw = json.dumps(config, sort_keys=True, allow_nan=False).encode()
            file.conversion["config_sha256"] = hashlib.sha256(raw).hexdigest()
        if file.backend == "auto":
            from ._weights import identify_module

            identify_module(file)
        yield file.backend, file


def load_backend(
    name: str = "auto",
    checkpoint=None,
    *,
    backend=None,
    model=None,
    device="cpu",
    tile=256,
    template=None,
    config=None,
    sha256=None,
    trust_checkpoint=False,
    engine=None,
    acceleration="auto",
    workspace_bytes=None,
    host_table_limit=None,
    **options,
) -> Backend:
    """Identify, authorize and load a local model for repeated calculations.

    Pass a checkpoint path, live module or family name plus checkpoint=.
    backend= is an alias for name=. Named and detected models both use
    automatic engines by default. For named MACE, NequIP and SevenNet,
    omitting engine with acceleration="off" or a specified row_batch keeps
    the legacy projected default. Pass engine="auto" explicitly for ordinary
    engine selection with acceleration off. Named MACE with mace_fast=True
    and no engine requests OMAT with projected fallback.

    Bare fitted tensors require the original native module as template=
    or a supported constructor config.
    A template is copied, never mutated. Only load files you trust.

    device="auto" prefers the current visible CUDA device, then CPU when
    CUDA is unavailable. The default is CPU. Explicit CUDA requests are strict.

    acceleration="auto" selects qualified exact optimizations on automatic
    engines. "off" disables these optimizations. Specific routes are strict.
    Inspect execution_summary(fc) and fc.metadata["engine"] after calculate().
    workspace_bytes and host_table_limit require a priced CUDA build.
    """
    name, checkpoint, model = _normalize(name, checkpoint, model)
    if backend is not None:
        if name != "auto":
            raise ValueError("use either name or backend=, and pass the model with checkpoint=")
        name = backend
    if engine is not None:
        options["engine"] = engine
    if acceleration not in ACCELERATION:
        raise ValueError(f"unknown acceleration, choose from {ACCELERATION}")
    for key, amount in (
        ("workspace_bytes", workspace_bytes),
        ("host_table_limit", host_table_limit),
    ):
        if amount is not None and (type(amount) is not int or amount < 1):
            raise ValueError(f"{key} must be a positive integer")
    limited = workspace_bytes is not None or host_table_limit is not None
    if limited and acceleration not in ("auto", "cuda"):
        raise ValueError("workspace limits require CUDA acceleration")
    _check_options(name, options)
    if name == "auto" and "spec" in options:
        name = "graph"
    options.update(device=device, tile=tile)
    # Keep the exact old opt-outs (including the named mace_fast fallback).
    # Selecting a family alone must not bypass the automatic planner.
    if (
        name == "auto"
        or acceleration == "rows"
        or (
            acceleration != "off"
            and options.get("row_batch") is None
            and not options.get("mace_fast")
        )
    ):
        options.setdefault("engine", "auto")
    with _source(name, checkpoint, model, template, config, sha256, trust_checkpoint) as (
        family,
        source,
    ):
        backend = _construct(family, source, options)
    backend.acceleration = acceleration
    if (
        family in ("mace", "nequip", "sevennet", "tace", "schnet", "chgnet", "mattersim")
        or acceleration not in ("auto", "off")
        or limited
    ):
        from ._accelerate.policy import configure

        configure(backend, acceleration, workspace_bytes, host_table_limit)
    return backend


def _resolve(backend, options):
    """Keep prebuilt adapters intact. Resolve the same inputs for every entry point."""
    if not callable(getattr(backend, "build", None)) and (
        isinstance(backend, (str, os.PathLike, Mapping))
        or callable(getattr(backend, "state_dict", None))
    ):
        return load_backend(backend, **options)
    if options:
        raise ValueError(
            "pass model options only when loading a backend. Set them in load_backend(...) "
            "and reuse the returned backend without additional options."
        )
    return backend


def plan(atoms, backend=None, **options):
    """Preview the engine and support for a structure path, ASE Atoms or Crystal.

    Supply a checkpoint, a name with load options, or a loaded backend.
    Without model input or a conflicting environment variable this retains
    the historical weight-free TACE estimate.
    """
    crystal = _as_crystal(atoms)
    if backend is None:
        backend = "auto" if "checkpoint" in options or "model" in options else _plan_backend()
    if isinstance(backend, str) and backend == "tace" and not options:
        # The historical OAM-L graph estimate is available without importing torch.
        from .tace import plan as tace_plan

        try:
            return tace_plan(crystal)
        except ImportError as exc:
            raise ImportError(
                "The weight-free TACE estimate requires ASE and matscipy. "
                "Install the tace extra, or supply your model with checkpoint=PATH "
                "(CLI --checkpoint PATH)."
            ) from exc
    backend = _resolve(backend, options)
    if not hasattr(backend, "plan"):
        raise ValueError("this backend does not provide a support plan")
    return backend.plan(crystal)


def _record_execution(net, info):
    """Annotate the actual plan or build in place without a second preflight."""
    engine = getattr(net, "engine", "auto")
    mode = getattr(net, "acceleration", "off")
    info.update(
        backend=f"mosaic.{net.name}",
        device=str(net.device),
        engine_requested=engine,
        acceleration=mode,
    )
    if mode == "off":
        status = "off"
    elif "acceleration_fallback" in info:
        status = "fallback"
    elif net._policy is not None:
        status = "selected"
    else:
        status = "skipped"
        if getattr(net, "mace_fast", False):
            reason = "mace_fast uses the legacy OMAT selection"
        elif getattr(net, "row_batch", None) is not None:
            reason = "row_batch fixes derivative batching"
        elif engine != "auto":
            reason = f"engine={engine} fixes the derivative method"
        elif getattr(net, "convention", "native") != "native":
            reason = "legacy TACE precision requested"
        else:
            reason = f"no qualified acceleration for the {net.name} adapter"
        info["acceleration_reason"] = reason
    info["acceleration_status"] = status
    return info


def _optimization(data):
    """Name a selected kernel without inferring it from the model or device."""
    if data.get("symmetry_method"):
        return "Signed symmetry"
    if data.get("edge_derivatives"):
        return "Split + grouped sites" if data.get("site_batch") else "Split derivatives"
    if data.get("fused_scatter") == "cuda-receiver-lists":
        return "CUDA receiver lists"
    if data.get("fused_scatter") is True:
        return "Fused scatter"
    if data.get("active_endpoints"):
        return "Active endpoints"
    if data.get("receiver_index"):
        return "CPU receiver lists"
    return None


def execution_summary(result):
    """Summarize one plan, IFCs object or metadata dictionary, including old archives."""
    data = result.metadata if isinstance(result, IFCs) else result
    if not isinstance(data, Mapping):
        raise TypeError("pass the result of plan(...), calculate(...) or IFCs.load(...)")
    family = data.get("backend", "unknown")
    engine = data.get("engine", "unrecorded")
    if "subengine" in data:
        engine = f"{engine} ({data['subengine']})"
    device = data.get("device", "unrecorded")
    reason = data.get("acceleration_fallback") or data.get("acceleration_reason")
    status = data.get("acceleration_status", "fallback" if reason else "unrecorded")
    if "acceleration" in data and data["acceleration"] != status:
        status = f"{status} ({data['acceleration']})"
    method = f"engine {engine}"
    if "engine" not in data and "derivative" in data:
        method = data["derivative"]
    summary = f"{family} | device {device} | {method} | acceleration {status}"
    if optimization := _optimization(data):
        summary += f" | {optimization}"
    elif data.get("cuda_route") == "full_list":
        summary += " | CUDA full lists"
        if data.get("optimization_reason"):
            summary += f" ({data['optimization_reason']})"
    if reason:
        # Keep the original preflight codes in JSON and existing archives.
        explanation = {
            "no reducing point action": "no usable point symmetry reduces this calculation",
            "weak field reduction": "too little symmetry reduction to justify the extra work",
            "retain the native polynomial kernel": "keeping the specialized MACE polynomial engine",
        }
        summary += f" | {explanation.get(reason, reason)}"
    if "mace_fallback" in data:
        summary += f" | MACE fallback ({data['mace_fallback']})"
    return summary
