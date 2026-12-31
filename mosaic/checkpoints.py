"""Content-based checkpoint inspection, without importing a model or unpickling.

The classification is a routing hint. Only the SHA-256 (or explicit caller
trust) can authorize a file, and the loaded architecture is checked separately.
"""

import hashlib
import io
import re
import shutil
import struct
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from ._bundle import MAX_HEADER as _HEADER
from ._bundle import discover, read_json_object
from ._mace_script import UnsupportedScript, head_metadata, script_config
from ._nequip_metadata import legacy_script, legacy_state, nequip_npz
from ._pickle_metadata import CONFIGS as _CONFIGS
from ._pickle_metadata import WEIGHTS as _WEIGHTS
from ._pickle_metadata import inspect_pickle, model_fields, model_heads
from ._registry import BACKENDS

# Keep the trust catalog independent of optional packages.
OMAT_MEDIUM = "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"
TACE_OAM_L = "448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a"
NEQUIP = {
    "63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa": "NequIP-OAM-S",
    "3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328": "NequIP-OAM-M",
    "5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f": "NequIP-OAM-L",
}
SEVENNET = {
    "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36": "SevenNet-0 (11Jul2024)",
    "5d389fafd512e6ae2830d74d0b66ffc49a55d3832653ff8e7bf7f1343013c1d1": "SevenNet-0 (22May2024)",
    "81791329b37d445f46b531578c182c41792d98c7814222c9e5dde276402225fd": "SevenNet-MF-0",
    "a7ff190d41efe5b8317a03d20a468e4036a1a3e64e0b14fdbab64ac3f4bfc09d": "SevenNet-l3i5",
}
CHGNET = {
    "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1": "CHGNet-0.3.0",
    "8eba3db0f35a2788bb3ae22885ad340591e27996f213c6643af522a633b50dad": "CHGNet-r2scan",
    "ef624f78b6db9d315b4ef256f1bb3207449924191b91720dc17d3f60c5df980e": "CHGNet-0.2.0",
}
MATTERSIM = {
    "e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5": "MatterSim-v1.0.0-5M",
}
TECE = {
    "9f36562582d931347c3904f763e820edcaf5f27c3f13beb6776e49fcc7de38bb": "TECE-OAM-RRA-1.0",
}
PROPHET = {
    "28b21122f4c6c1a7c5fe9bac8a0182edf9d24a7a65a72a9ca80b8d12d4620514": "Prophet-OAME-MBD",
}
_PINS = {
    "mace": {OMAT_MEDIUM: "MACE-OMAT-0-medium"},
    "nequip": NEQUIP,
    "sevennet": SEVENNET,
    "tace": {TACE_OAM_L: "TACE-OAM-L"},
    "chgnet": CHGNET,
    "mattersim": MATTERSIM,
    "tece": TECE,
    "prophet": PROPHET,
}


def _fingerprints(words):
    """Use several characteristic names together, including prefixed state keys."""
    matches = set()
    # A package name in a sentence or a path is not a class or state key.
    paths = [
        "." + w.partition(" ")[0] + "." for w in words if re.fullmatch(r"[\w.]+(?: [\w.]+)?", w)
    ]

    def scopes(name):
        token = "." + name + "."
        return {key.partition(token)[0] for key in paths if token in key}

    def paired(left, right):
        # A teacher and a student in different namespaces are distinct models.
        return bool(scopes(left) & scopes(right))

    if scopes("mace.modules.models") or paired(
        "node_embedding.linear", "products.0.symmetric_contractions"
    ):
        matches.add("mace")
    convnet = {
        key[: match.start()]
        for key in paths
        if (match := re.search(r"\.(?:layer\d+_)?convnet\.", key))
    }
    if (
        scopes("nequip.nn.graph_model")
        or scopes("nequip.nn._graph_model")
        or scopes("nequip.model")
        or scopes("allegro.model.AllegroModel")
        or legacy_state(words)
        or scopes("edge_norm._rmax_recip") & (convnet | scopes("allegro"))
    ):
        matches.add("nequip")
    if (
        scopes("sevenn.nn.sequential")
        or paired("onehot_to_feature_x", "0_convolution")
        or {"num_convolution_layer", "model_state_dict", "config"} <= words
    ):
        matches.add("sevennet")
    if paired("readout_fn.representation", "readout_fn.atomic_numbers"):
        attention = "attn" in words or scopes("rejector.key_proj")
        matches.add("tece" if attention else "tace")
    if scopes("prophet.model") or paired("layers.0.tpconv.0", "node_z_emb_fn1.weight"):
        matches.add("prophet")
    if scopes("chgnet.model.model") or paired("atom_conv_layers.0", "bond_basis_expansion"):
        matches.add("chgnet")
    if scopes("mattersim.forcefield.m3gnet.m3gnet") or (
        paired("graph_conv.0.gated_mlp_atom", "rbf.fnr_weights")
    ):
        matches.add("mattersim")
    if scopes("torch_geometric.nn.models.schnet") or (
        paired("distance_expansion.offset", "interactions.0.conv.lin1.weight")
    ):
        matches.add("schnet")
    if "mosaic_spec" in words:
        matches.add("graph")
    return matches


def _weights_backend(spec):
    if (
        not isinstance(spec, dict)
        or spec.get("format") != "mosaic.weights/1"
        or spec.get("backend") not in BACKENDS
        or ("config" in spec and not isinstance(spec["config"], dict))
    ):
        raise ValueError("invalid MOSAIC weights metadata")
    return spec["backend"]


def _header(stream, details):
    first = stream.read(8)
    stream.seek(0)
    if first.startswith(b"PK\x03\x04"):
        with ZipFile(stream) as archive:
            paths = [m.filename for m in archive.infolist() if not m.is_dir()]
            if len(set(paths)) != len(paths):
                raise ValueError("duplicate checkpoint archive member")
            # A torch archive uses one outer directory. Other containers may
            # place metadata at the root. Never combine different subtrees.
            roots = {path.partition("/")[0] for path in paths}
            prefix = next(iter(roots)) + "/" if len(roots) == 1 else ""
            entries = {path.removeprefix(prefix): path for path in paths}
            if nequip_npz(archive, entries):
                return "nequip-npz", {"nequip"}
            if {"model/eager_model.pkl", "model/package_metadata.txt"} <= entries.keys():
                if any(k.startswith("allegro/") for k in entries):
                    details["metadata"] = {"allegro": True}
                return "nequip-package", {"nequip"}
            if (
                "archive_format" in entries
                or "serialized_exported_program.json" in archive.namelist()
            ):
                if (
                    "models/model.json" in entries
                    or "serialized_exported_program.json" in archive.namelist()
                ):
                    return "torch-export", {"graph"} if "extra/mosaic.json" in entries else set()
                if any("aotinductor/" in s for s in entries):
                    return "aotinductor", set()
            if "constants.pkl" in entries:
                if "extra/mosaic.json" in entries:
                    return "torchscript", {"graph"}
                if metadata := legacy_script(archive, entries):
                    details["metadata"] = metadata
                    return "nequip-legacy-torchscript", {"nequip"}
                if {"extra/type_names", "extra/r_max", "extra/model_dtype"} <= entries.keys():
                    return "nequip-torchscript", {"nequip"}
                if {
                    "extra/chemical_symbols_to_index",
                    "extra/cutoff",
                    "extra/model_type",
                } <= entries.keys():
                    return "sevennet-deploy", {"sevennet"}
                if script := script_config(archive):
                    if metadata := head_metadata(script[1].get("heads")):
                        details["metadata"] = metadata
                    return "mace-torchscript", {"mace"}
                return "torchscript", set()
            if "data.pkl" not in entries:
                return "zip", set()
            with archive.open(entries["data.pkl"]) as metadata:
                words, module, complete, nequip_training, heads = inspect_pickle(
                    metadata.read(_HEADER)
                )
    elif len(first) == 8 and 0 < (size := int.from_bytes(first, "little")) <= _HEADER:
        # The little-endian byte count can resemble a pickle protocol
        # marker (e.g. 640 = 0x0280). Test the complete length first.
        stream.seek(8)
        raw = stream.read(size)
        if not raw.startswith(b"{"):
            return "unknown", set()
        if len(raw) != size:
            raise ValueError("truncated safetensors header")
        header = read_json_object(io.BytesIO(raw))
        families = _fingerprints(set(header))
        if legacy_state(header):
            details["metadata"] = {"layout": "nequip-legacy-state"}
        config = header.get("__metadata__", {}).get("mosaic")
        if config:
            spec = read_json_object(io.BytesIO(config.encode("utf-8")))
            families.add(_weights_backend(spec))
            if spec.get("config"):
                details["architecture"] = "embedded"
                if families == {"mace"} and (meta := head_metadata(spec["config"].get("heads"))):
                    details["metadata"] = meta
        if families == {"nequip"} and any("allegro." in key for key in header):
            details.setdefault("metadata", {})["allegro"] = True
        return "safetensors", families
    elif first.startswith(b"{"):
        # Prophet stores a single JSON line followed by a torch.save archive.
        line = stream.readline(_HEADER)
        if not line.endswith(b"\n") or not stream.read(4).startswith(b"PK\x03\x04"):
            return "unknown", set()
        info = read_json_object(io.BytesIO(line))
        if (
            isinstance(info, dict)
            and str(info.get("model_name", "")).startswith("prophet")
            and {"atomic_numbers", "cutoffs", "n_layers"} <= info.keys()
        ):
            return "prophet-training", {"prophet"}
        return "unknown", set()
    elif first.startswith(b"\x80") and len(first) > 1 and 1 <= first[1] <= 5:
        words, module, complete, nequip_training, heads = inspect_pickle(stream.read(_HEADER))
    else:
        return "unknown", set()

    families = _fingerprints(words)
    if families == {"mace"} and (meta := head_metadata(heads)):
        details["metadata"] = meta
    if module:
        fmt = "torch-module"
    elif {"_modules", "_parameters"} <= words:
        # These strings alone cannot establish a native module. Never let
        # them switch a tensor checkpoint to executable deserialization.
        fmt = "torch-pickle"
        details["architecture"] = "unknown"
    elif legacy_state(words):
        fmt = "nequip-legacy-state"
    elif {"pytorch-lightning_version", "hyper_parameters", "state_dict"} <= words:
        fmt = "lightning"
        if "nequip" in families and nequip_training:
            details["metadata"] = {"training": "nequip"}
            details["architecture"] = "embedded"
    elif "model_state_dict" in words and "config" in words and "sevennet" in families:
        fmt = "sevennet-training"
        _sevennet_details(words, details)
    elif "state_dict" in words and "model_args" in words and "chgnet" in families:
        fmt = "chgnet-training"
    elif "model" in words and "model_args" in words and "mattersim" in families:
        fmt = "mattersim-training"
    elif "state_dict" in words and "cfg" in words and "tece" in families:
        fmt = "tece-training"
    elif words.intersection(_WEIGHTS):
        fmt = "torch-checkpoint"
    else:
        fmt = "torch-state"
    if families == {"nequip"} and any("allegro." in w for w in words):
        details.setdefault("metadata", {})["allegro"] = True
    if fmt in ("torch-state", "torch-checkpoint", "nequip-legacy-state", "lightning"):
        if words.intersection(_CONFIGS) or ("tace" in families and {"cfg", "state_dict"} <= words):
            details["architecture"] = "embedded"
        elif not complete or (
            fmt == "torch-state"
            and not any(
                "_rebuild_tensor" in key or key.endswith((".weight", ".bias")) for key in words
            )
        ):
            details["architecture"] = "unknown"
    return fmt, families


def _sevennet_details(words, details):
    if "is_train_bec" in words and any(k.endswith("predict_bec.linear.weight") for k in words):
        details.update(
            architecture="unsupported",
            reason="SevenNet includes a Born effective charge head. "
            "Supply a supported energy-only SevenNet training checkpoint.",
        )


def _legacy_weights(info):
    return info["format"] == "nequip-legacy-state" or (
        info.get("metadata", {}).get("layout") == "nequip-legacy-state"
    )


def _architecture_error(family, fmt):
    if fmt == "nequip-legacy-state":
        return (
            "Legacy NequIP weights need the original architecture, type order and cutoff. "
            "Supply a matching unfrozen NequIP deployment as template= "
            "(--template with its own --template-sha256), or deploy the fit with "
            "the original runtime and resolved training configuration."
        )
    label = {"mace": "MACE", "chgnet": "CHGNet", "nequip": "NequIP"}.get(family, family)
    detail = {
        "mace": " Include the interaction classes, irreps, species order and layer normalizations.",
        "chgnet": " Use the training model_args, including atom and bond cutoffs and readout.",
        "nequip": " Use the resolved model constructor, type names, dtype, seed and r_max.",
    }.get(family, "")
    return (
        f"{label or 'Model'} weights need the original architecture. "
        "Supply config= (--config) or template= (--template with its own --template-sha256)."
        + detail
    )


def _diagnostics(info):
    """Describe what the header can establish, independently of authorization."""
    fmt, family = info["format"], info["backend"]
    if family == "nequip" and _legacy_weights(info):
        info.update(
            architecture="required", reason=_architecture_error(family, "nequip-legacy-state")
        )
    elif fmt == "nequip-npz":
        info.update(
            architecture="unsupported",
            reason="NequIP NPZ parameters are not a PyTorch model. Use the original runtime "
            "or supply a compatible differentiable NequIP export.",
        )
    elif fmt == "sevennet-deploy":
        info.update(
            architecture="unsupported",
            reason="Frozen deployment. Use the SevenNet training checkpoint.",
        )
    elif family and "architecture" not in info:
        if (
            fmt
            in (
                "torch-state",
                "torch-checkpoint",
                "safetensors",
                "nequip-legacy-state",
                "lightning",
                "memory-state",
                "memory-checkpoint",
            )
            or info.get("sha256_kind") == "bundle"
        ):
            info.update(architecture="required", reason=_architecture_error(family, fmt))
        else:
            info["architecture"] = "embedded"
    return info


def _inspect_file(path):
    details = {}
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        try:
            fmt, families = _header(stream, details)
        except UnsupportedScript as exc:
            fmt, families, details = "torchscript", set(), {"reason": str(exc)}
        except (
            BadZipFile,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            EOFError,
            RuntimeError,
            OverflowError,
            struct.error,
        ) as exc:
            raise ValueError("invalid checkpoint header") from exc
    # A trust entry must never choose an adapter or resolve an ambiguous header.
    family = next(iter(families)) if len(families) == 1 else None
    known = _PINS.get(family, {}).get(digest)
    return _diagnostics(
        {
            "backend": family,
            "candidates": sorted(families),
            "format": fmt,
            "sha256": digest,
            "known_model": known,
            "requires_trust": known is None,
            **details,
        }
    )


def _unwrap(model):
    """Follow only standard PyTorch wrappers, without importing optional backends."""
    wrappers = {
        ("torch.nn.parallel.data_parallel", "DataParallel"): "module",
        ("torch.nn.parallel.distributed", "DistributedDataParallel"): "module",
        ("torch._dynamo.eval_frame", "OptimizedModule"): "_orig_mod",
    }
    seen = set()
    while field_name := wrappers.get((type(model).__module__, type(model).__name__)):
        if id(model) in seen:
            raise ValueError("cyclic module wrapper")
        seen.add(id(model))
        model = getattr(model, field_name)
    return model


def identify(checkpoint=None, *, model=None):
    """Identify a local checkpoint by content or a live module by its type.

    This is a non-executing file probe, not a loader or proof of compatibility.
    An unknown or ambiguous input has backend=None and a list of candidates.
    """
    if (checkpoint is None) == (model is None):
        raise ValueError("supply either model or checkpoint")
    if checkpoint is not None and not isinstance(checkpoint, (str, PathLike, Mapping)):
        if not callable(getattr(checkpoint, "state_dict", None)):
            raise TypeError("expected a file, state dictionary or PyTorch module")
        model, checkpoint = checkpoint, None
    if isinstance(checkpoint, Mapping):
        if not all(isinstance(k, str) for k in checkpoint):
            raise ValueError("expected named tensors in state dictionary")
        # Inspect only model namespaces. Optimizer or scheduler state can
        # contain unrelated names and is never a source of fitted weights.
        names = model_fields(checkpoint)
        wrapped = any(isinstance(checkpoint.get(k), Mapping) for k in _WEIGHTS)
        families = _fingerprints(names)
        details = {}
        if names.intersection(_CONFIGS) or {"cfg", "state_dict"} <= names:
            details["architecture"] = "embedded"
        if legacy_state(names):
            details["metadata"] = {"layout": "nequip-legacy-state"}
        if families == {"sevennet"}:
            _sevennet_details(names, details)
        if families == {"mace"} and (meta := head_metadata(model_heads(checkpoint))):
            details["metadata"] = meta
        return _diagnostics(
            {
                "backend": next(iter(families)) if len(families) == 1 else None,
                "candidates": sorted(families),
                "format": "memory-checkpoint" if wrapped else "memory-state",
                "requires_trust": False,
                **details,
            }
        )
    if model is None:
        path = Path(checkpoint).expanduser()
        bundle = discover(path)
        return bundle.inspect() if bundle else _inspect_file(path)
    model = _unwrap(model)
    cls = type(model)
    if cls.__name__ == "ModuleDict" and cls.__module__ == "torch.nn.modules.container":
        families = {identify(model=m)["backend"] for m in model.values()}
        families = {"nequip"} if families == {"nequip"} else set()
    elif hasattr(model, "mosaic_spec"):
        families = {"graph"}
    elif cls.__module__ == "tace.models.adapter" and cls.__name__ == "TensorModel":
        layers = model.readout_fn.representation.interactions
        families = {
            "tece" if any(type(x).__name__ == "uvSO2Interaction" for x in layers) else "tace"
        }
    elif cls.__module__ == "torch.jit._script" and hasattr(model, "original_name"):
        origin = model._c._type().qualified_name()
        if hasattr(model, "_mosaic_legacy") and ".nequip.nn." in origin:
            families = {"nequip"}
        elif getattr(model, "original_name", None) == "GraphModel":
            families = _fingerprints({origin})
        else:
            families = set()
    else:
        # torch.package assigns each importer its own private module root.
        # Demangle only live class names, never arbitrary state or config keys.
        origin = re.sub(r"^<torch_package_[0-9]+>\.", "", cls.__module__)
        families = _fingerprints({origin + "." + cls.__name__})
    details = {}
    if families == {"mace"} and (meta := head_metadata(getattr(model, "heads", None))):
        details["metadata"] = meta
    return _diagnostics(
        {
            "backend": next(iter(families)) if len(families) == 1 else None,
            "candidates": sorted(families),
            "format": "live",
            "requires_trust": False,
            **details,
        }
    )


def _choose(info):
    if info["backend"]:
        return info["backend"]
    if info.get("reason"):
        raise ValueError(info["reason"])
    if info["format"] == "aotinductor":
        raise ValueError("compiled inference artifacts require a differentiable source model")
    if info["candidates"]:
        raise ValueError(
            f"ambiguous checkpoint, choose a backend from {info['candidates']} "
            "using backend= or --backend"
        )
    raise ValueError(
        f"cannot identify {info['format']} model. Use backend= or --backend to select a "
        "family. For bare weights supply the original architecture with --config or --template."
    )


@dataclass
class _File:
    path: Path | None
    info: dict
    backend: str
    template: object = None
    config: dict | None = None
    conversion: dict = field(default_factory=dict)
    restoration: dict = field(default_factory=dict)
    module: object = None
    state: dict | None = None
    automatic: bool = False


@dataclass(frozen=True)
class _Selection:
    """Identity observed during discovery. Never an authorization pin."""

    path: Path
    digest: str


class _CheckpointError(ValueError):
    """Machine-readable snapshot errors, also handled as ordinary value errors."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@contextmanager
def _snapshot(path, backend, *, sha256=None, trust_checkpoint=False):
    """Detect, authorize and deserialize the same private copy, irrespective of suffix."""
    if type(trust_checkpoint) is not bool:
        raise ValueError("trust_checkpoint must be a boolean")
    if sha256 is not None and (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in sha256)
    ):
        raise ValueError("expected 64 hexadecimal characters for SHA-256")
    with TemporaryDirectory() as tmp:
        copy = Path(tmp) / "model"
        source = path.path if isinstance(path, _Selection) else Path(path).expanduser()
        bundle = discover(source)
        if bundle:
            info = bundle.snapshot(copy).inspect()
        else:
            shutil.copyfile(source, copy)
            info = _inspect_file(copy)
        digest = info["sha256"]
        if isinstance(path, _Selection) and digest != path.digest:
            raise _CheckpointError(
                "model_changed",
                "selected model changed since discovery. Run 'mosaic models list' again.",
            )
        if sha256 is not None and digest != sha256.lower():
            raise _CheckpointError(
                "digest_mismatch",
                "checkpoint SHA-256 mismatch. Verify the file and expected digest with "
                "the trusted model provider before loading.",
            )
        # A serialized Python module can declare its contract on the
        # class. Such metadata is unavailable to a non-executing probe.
        automatic = backend == "auto"
        if automatic and (info["candidates"] or info["format"] != "torch-module"):
            backend = _choose(info)
        if backend == "tace" and trust_checkpoint:
            raise _CheckpointError(
                "authorization_required",
                "TACE requires a trusted SHA-256. Use sha256= or --sha256 instead of a trust override.",
            )
        if sha256 is None and digest not in _PINS.get(backend, {}) and not trust_checkpoint:
            if backend == "tace":
                raise _CheckpointError(
                    "authorization_required",
                    "TACE requires a trusted SHA-256. Supply sha256= or --sha256.",
                )
            raise _CheckpointError(
                "authorization_required",
                "unknown checkpoint SHA-256. Model loading can execute code. "
                "Pass an independently trusted digest with sha256= (CLI --sha256). "
                "Use trust_checkpoint=True (CLI --trust-checkpoint) only for files you trust.",
            )
        if info["candidates"] and backend not in info["candidates"]:
            raise ValueError(f"checkpoint appears to be {info['candidates']}, not {backend}")
        suffix = {"nequip-package": ".nequip.zip", "lightning": ".ckpt"}.get(info["format"], ".pt")
        if not bundle:
            copy = copy.rename(copy.with_suffix(suffix))
        yield _File(copy, info, backend, automatic=automatic)
