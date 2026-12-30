"""Turn trusted training containers into exact, private eager models."""

import hashlib
import io
import json
import pickle
import sys
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
from threading import RLock
from zipfile import BadZipFile

import torch

from ._pickle_metadata import constructors
from .checkpoints import (
    _HEADER,
    _WEIGHTS,
    _architecture_error,
    _CheckpointError,
    _choose,
    _File,
    _snapshot,
    _unwrap,
    identify,
)


def _state_digest(model):
    """Hash named tensors of a live model, before any dtype promotion."""
    return _tensor_digest(model.state_dict())


def _tensor_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("expected a model state of dense tensors")
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":"))
        h.update(header.encode("utf8") + b"\0")
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def _private_copy(model, backend):
    """Keep the trained FX graphs, including the exact stored coupling tensors.

    e3nn's codegen mixin pickles FX children during deepcopy. Unpickling
    retraces the graph and can fold a Wigner tensor into a new, stale
    _tensor_constant before a fine-tuned state is applied. Copy these
    children directly so state loading updates the tensors actually used.
    """
    result = deepcopy(model)
    if backend == "mace":
        from ._mace_native import preserve_scalars

        preserve_scalars(model, result)
    memo = {}
    for path, layer in model.named_modules():
        for key in getattr(layer, "__codegen__", ()):
            graph = getattr(layer, key)
            if isinstance(graph, torch.fx.GraphModule):
                setattr(result.get_submodule(path), key, deepcopy(graph, memo))
    return result


@contextmanager
def model_source(checkpoint, backend, *, sha256, trust_checkpoint):
    """Run native imports and constructors on a private, authorized snapshot."""
    if type(trust_checkpoint) is not bool:
        raise ValueError("trust_checkpoint must be a boolean")
    if isinstance(checkpoint, torch.nn.Module):
        if sha256 is not None or trust_checkpoint:
            raise ValueError("sha256 and trust_checkpoint apply only to files")
        with torch.random.fork_rng(devices=[]), redirect_stdout(sys.stderr):
            module = _private_copy(checkpoint, backend)
            yield module, _state_digest(module)
        return
    if isinstance(checkpoint, _File):
        if checkpoint.backend != backend:
            raise ValueError("inconsistent checkpoint backend")
        context = nullcontext(checkpoint)
    else:
        context = _snapshot(checkpoint, backend, sha256=sha256, trust_checkpoint=trust_checkpoint)
    with context as source, torch.random.fork_rng(devices=[]), redirect_stdout(sys.stderr):
        try:
            yield source, source.info["sha256"]
        except pickle.UnpicklingError as exc:
            if source.info["format"] != "torch-module":
                raise _CheckpointError(
                    "unsupported_format",
                    f"Restricted loading rejected the {backend} checkpoint. Export plain "
                    "tensor weights and the matching constructor or a supported native model.",
                ) from exc
            raise ValueError(f"could not read a native {backend} checkpoint") from exc
        except (EOFError, BadZipFile) as exc:
            raise ValueError(f"could not read a native {backend} checkpoint") from exc


def identify_module(source):
    """Resolve class-level metadata once, only after file authorization."""
    with model_source(source, "auto", sha256=None, trust_checkpoint=False):
        payload = unpack(source)
        if not isinstance(payload, torch.nn.Module):
            raise TypeError("cannot identify the stored model")
        source.backend = _choose(identify(model=payload))
        if source.backend == "tace":
            raise ValueError("TACE files require a weights-only state and a native configuration")
        source.module = payload


def provenance(checkpoint):
    """Keep the conversion record shared while the native loader fills it."""
    if isinstance(checkpoint, torch.nn.Module):
        return {"checkpoint_format": "live"}, "state_dict"
    if not isinstance(checkpoint, _File):
        return {}, "file"
    source = {
        "checkpoint_format": checkpoint.info["format"],
        "conversion": checkpoint.conversion,
    }
    if checkpoint.backend == "mace" and checkpoint.info["format"] == "torch-module":
        # Restoration diagnostics are not part of the architecture identity
        # compared against archives written by earlier releases.
        source["restoration"] = checkpoint.restoration
    if checkpoint.state is not None:
        return source, "state_dict"
    if checkpoint.info.get("sha256_kind") == "bundle":
        source["weight_files"] = list(checkpoint.info["weight_files"])
        return source, "bundle"
    return source, "file"


def _state(data):
    return (
        isinstance(data, Mapping)
        and bool(data)
        and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in data.items())
    )


def memory_state(state, backend, info):
    """Snapshot just the fitted tensors and constructor, without the optimizer."""
    conversion = {}
    state, config = _payload(state, backend, conversion)
    if not _state(state):
        raise ValueError(
            "expected a nonempty state_dict of named tensors or use model= for a module"
        )
    if info["candidates"] and backend not in info["candidates"]:
        raise ValueError(f"state dictionary appears to be {info['candidates']}")
    data = {k: v.detach().to("cpu", copy=True) for k, v in state.items()}
    return _File(
        None,
        dict(info, sha256=_tensor_digest(data)),
        backend,
        state=data,
        config=deepcopy(config),
        conversion=conversion,
    )


def strict_load(model, state, source, *, migrate=None):
    """Accept only complete states. Never round fitted FP64 tensors via FP32."""
    if not _state(state):
        raise ValueError("expected a nonempty state dictionary of named tensors")
    model.double()
    expected = model.state_dict()
    removed = ""
    # A native scope such as "model." is common in NequIP. A subset
    # already in the target namespace may only lack legacy buffers.
    while not state.keys() <= expected.keys():
        prefix = next(
            (
                s
                for s in ("module.", "_orig_mod.", "model.", "net.")
                if all(k.startswith(s) for k in state)
            ),
            None,
        )
        if not prefix:
            break
        state = {k[len(prefix) :]: v for k, v in state.items()}
        removed += prefix
    if removed:
        source.conversion["removed_prefix"] = removed
    if migrate is not None:
        state = migrate(expected, dict(state), source.conversion)
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())[:3]
        extra = sorted(state.keys() - expected.keys())[:3]
        raise ValueError(f"incompatible state dictionary, missing {missing}, unexpected {extra}")
    for key, value in state.items():
        target = expected[key]
        if (
            value.shape != target.shape
            or value.layout != torch.strided
            or (
                value.dtype != target.dtype
                and not (value.is_floating_point() and target.is_floating_point())
            )
        ):
            raise ValueError(f"incompatible checkpoint tensor {key}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"nonfinite checkpoint tensor {key}")
    model.load_state_dict(state, strict=True)
    # Tied parameters, custom load hooks and dtype casts can otherwise
    # silently replace a fitted value, even with strict=True.
    for key, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), state[key].detach().cpu()):
            raise ValueError(f"conversion did not preserve tensor {key}")
    return model


def _safe_weights(path, backend):
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("install safetensors to read this checkpoint") from exc
    with safe_open(path, framework="pt", device="cpu") as file:
        names = file.keys()
        state = {k: file.get_tensor(k) for k in names}
        meta = file.metadata() or {}
    config = None
    if "mosaic" in meta:
        config = _constructor(json.loads(meta["mosaic"]), backend)
    return state, config


def _constructor(record, backend):
    from .checkpoints import _weights_backend

    if _weights_backend(record) != backend or (
        "config" in record and not isinstance(record["config"], dict)
    ):
        raise ValueError("invalid MOSAIC weights metadata")
    return record.get("config")


def _bundle_weights(source):
    """Require exact ownership of every named tensor, independent of shard order."""
    from ._bundle import read_object

    root, info = source.path, source.info
    config = None
    if "config.json" in info["members"]:
        config = read_object(root / "config.json")
        if "format" in config:
            config = _constructor(config, source.backend)
    expected = {}
    if info["index"]:
        for key, name in read_object(root / info["index"])["weight_map"].items():
            expected.setdefault(name, set()).add(key)
    state = {}
    for name in info["weight_files"]:
        if info["format"].startswith("safetensors-"):
            shard, record = _safe_weights(root / name, source.backend)
            if record is not None:
                if config is not None and record != config:
                    raise ValueError("inconsistent architectures across checkpoint members")
                config = record
        else:
            shard = torch.load(root / name, map_location="cpu", weights_only=True)
        if not _state(shard):
            raise ValueError("each checkpoint shard must contain only named tensors")
        if expected and expected[name] != shard.keys():
            raise ValueError(f"weight_map disagrees with tensors in {name}")
        state.update(shard)
    if config is None:
        return state
    return {"state_dict": state, "config": config}


_SEVENNET_LOCK = RLock()


def _sevennet_training(path):
    """Older SevenNet training configs include NumPy float arrays.

    Restrict the exception to the pinned SevenNet runtime and an authorized
    training file. Never derive the allowlist from globals in a checkpoint.
    PyTorch stores its allowlist globally, so retain existing registrations.
    """
    import numpy as np

    numeric = (
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype("float32")),
        type(np.dtype("float64")),
    )
    with _SEVENNET_LOCK:
        previous = torch.serialization.get_safe_globals()
        with torch.serialization.safe_globals([t for t in numeric if t not in previous]):
            return torch.load(path, map_location="cpu", weights_only=True)


def _read(source):
    if source.state is not None:
        return source.state
    fmt = source.info["format"]
    if source.info.get("architecture") == "unsupported":
        raise _CheckpointError("unsupported_format", source.info["reason"])
    if fmt == "prophet-training":
        with source.path.open("rb") as f:
            config = json.loads(f.readline(_HEADER))
            state = torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=True)
        return {"config": config, "state_dict": state}
    if fmt == "tece-training":
        return torch.load(source.path, map_location="cpu", weights_only=True)
    if fmt == "sevennet-training" and source.backend == "sevennet":
        return _sevennet_training(source.path)
    if source.info.get("sha256_kind") == "bundle":
        return _bundle_weights(source)
    if fmt == "safetensors":
        state, config = _safe_weights(source.path, source.backend)
        if config is not None:
            return {"state_dict": state, "config": config}
        return state
    if source.backend == "tace":
        if fmt not in ("torch-state", "torch-checkpoint"):
            raise ValueError("TACE requires a weights-only checkpoint with a native configuration")
        return torch.load(source.path, map_location="cpu", weights_only=True)
    if fmt == "mace-torchscript":
        from ._mace_script import read_script

        return read_script(source)
    if fmt in ("torch-export", "aotinductor"):
        raise ValueError("need an eager native model or a differentiable graph contract")
    if fmt == "torchscript":
        raise ValueError(
            source.info.get("reason")
            or "TorchScript requires the MOSAIC site energy contract or a reconstructible MACE config"
        )
    if fmt in ("zip", "unknown", "nequip-package"):
        raise ValueError(f"unsupported {fmt} container for {source.backend}")
    if fmt == "torch-module" and source.backend == "mace":
        from ._mace_native import read_native

        return read_native(source)
    # A training dictionary must not silently fall back to arbitrary pickle
    # execution if the restricted loader rejects part of its contents.
    return torch.load(source.path, map_location="cpu", weights_only=fmt != "torch-module")


def _payload(data, backend, conversion):
    """Peel only unambiguous training containers, never arbitrary nested tensors."""
    if not isinstance(data, Mapping) or _state(data):
        return data, None
    if backend in ("tece", "tace") and "cfg" in data and "state_dict" in data:
        params = dict(data)
        data = {"state_dict": params.pop("state_dict"), "config": params}
    config = None
    for depth in range(2):
        for key, candidate in constructors(data):
            if candidate is None or (isinstance(candidate, Mapping) and not candidate):
                continue
            if config is not None:
                raise ValueError("multiple architecture configurations supplied")
            config = candidate
            if key not in data:
                conversion["trainer_config"] = key
        keys = [k for k in _WEIGHTS if isinstance(data.get(k), (Mapping, torch.nn.Module))]
        if len(keys) != 1:
            raise ValueError("expected one model, state_dict, model_state_dict or weights payload")
        key = keys[0]
        data = data[key]
        if depth or key != "model" or not isinstance(data, Mapping) or _state(data):
            conversion["weights_key"] = key
            break
        conversion["wrapper"] = key
    return data, config


def unpack(source, *, migrate=None):
    """Return a module or an explicit (configuration, state_dict) pair."""
    if isinstance(source, torch.nn.Module):
        return source
    if source.module is not None:
        return source.module
    data, config = _payload(_read(source), source.backend, source.conversion)
    if source.config is not None:
        if config is not None:
            raise ValueError("multiple architecture configurations supplied")
        config = source.config
    if isinstance(data, torch.nn.Module):
        if source.config is not None or source.template is not None:
            raise ValueError("a serialized module already contains its architecture")
        model = _unwrap(data)
        if model is not data:
            source.conversion["module_wrapper"] = type(data).__name__
        return model
    if not _state(data):
        raise ValueError("expected a PyTorch energy model or a complete state dictionary")
    if source.template is not None:
        if config is not None:
            raise ValueError("supply a template only for weights without an architecture")
        model = _private_copy(source.template, source.backend).cpu()
        source.conversion["template_state_sha256"] = _state_digest(model)
        return strict_load(model, data, source, migrate=migrate)
    if not isinstance(config, Mapping) or not config:
        raise _CheckpointError(
            "architecture_required", _architecture_error(source.backend, source.info["format"])
        )
    source.conversion["reconstruction"] = source.backend
    return dict(config), data


def restore(source, factory=None, *, migrate=None):
    payload = unpack(source, migrate=migrate)
    if isinstance(payload, torch.nn.Module):
        return payload
    if factory is None:
        raise ValueError("this architecture requires an eager template for a state dictionary")
    config, state = payload
    return strict_load(factory(config, state), state, source, migrate=migrate)
