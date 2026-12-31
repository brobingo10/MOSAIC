"""Compatibility with MACE TorchScript exports, including pre-buffer normalization."""

import ast
import math
from zipfile import ZipFile

from ._bundle import MAX_HEADER, read_json_object

_CONFIGS = {"extra/config.json", "extra/config.yaml", "extra/config.yml"}
_MACE_MODELS = "code/__torch__/mace/modules/models"
_MULTIPLE = "Multiple TorchScript configuration files. Re-export with a single configuration."


class UnsupportedScript(ValueError):
    """Explain an unsupported archive without claiming it can be reconstructed."""


class HeadSelectionError(ValueError):
    """The authorized runtime knows which MACE energy heads can be selected."""

    def __init__(self, heads):
        self.heads = list(heads)
        super().__init__(f"choose exactly one MACE head from {self.heads}")


def head_metadata(heads):
    """Return ordered, unambiguous names for display. The loader checks the real model."""
    if isinstance(heads, str):
        # Older MACE exports wrote the repr of a list inside the JSON.
        if len(heads) > 8192 or not heads.lstrip().startswith(("[", "(")):
            return {}
        try:
            heads = ast.literal_eval(heads)
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            return {}
    if not isinstance(heads, (list, tuple)) or not 1 <= len(heads) <= 256:
        return {}
    if not all(
        isinstance(h, str) and h.strip() and len(h) <= 512 and h.isprintable() for h in heads
    ) or len(set(heads)) != len(heads):
        return {}
    return {"heads": list(heads)}


def script_config(archive):
    """Read bounded JSON only. Older exporters used a YAML suffix for JSON."""
    # A MACE module path permits checking alternative metadata names. It cannot
    # establish the architecture by itself, and we never import archived code.
    mace_code = False
    extras = []
    for member in archive.infolist():
        path = member.filename.partition("/")[2]
        if path == _MACE_MODELS + ".py" or path.startswith(_MACE_MODELS + "/"):
            mace_code = True
        if path.startswith("extra/") and not member.is_dir():
            extras.append((path, member))
    known = [(path, member) for path, member in extras if path in _CONFIGS]
    if len(known) > 1:
        raise UnsupportedScript(_MULTIPLE)
    if not known and not mace_code:
        return None

    candidates = known or extras
    if sum(member.file_size for _, member in candidates) > MAX_HEADER:
        raise UnsupportedScript("TorchScript configuration metadata exceeds 4 MiB.")
    match = None
    for path, member in candidates:
        try:
            with archive.open(member) as stream:
                config = read_json_object(stream)
        except (ValueError, RecursionError):
            continue  # An extra file might just contain an exporter revision.
        if not all(isinstance(config.get(k), str) for k in ("interaction_cls", "MLP_irreps")):
            continue
        if not known and not {"atomic_numbers", "r_max", "num_interactions"} <= config.keys():
            continue
        if match is not None:
            raise UnsupportedScript(_MULTIPLE)
        match = path.removeprefix("extra/"), config
    if mace_code and match is None:
        raise UnsupportedScript(
            "MACE TorchScript needs an embedded JSON configuration with interaction_cls "
            "and MLP_irreps. Re-export with config.json or use the original MACE checkpoint."
        )
    return match


def read_script(source):
    """Reconstruct the exact state from an already authorized private snapshot."""
    import torch

    with ZipFile(source.path) as archive:
        record = script_config(archive)
    if record is None:
        raise ValueError("missing MACE TorchScript configuration")
    name, config = record
    source.conversion["script_config"] = name
    compiled = torch.jit.load(str(source.path), map_location="cpu")
    state = compiled.state_dict()
    if hasattr(compiled, "heads") and "heads" in config:
        heads = config["heads"]
        if isinstance(heads, str):
            try:
                heads = ast.literal_eval(heads)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("invalid MACE head metadata") from exc
        if not isinstance(heads, (list, tuple)) or list(heads) != list(compiled.heads):
            raise ValueError("MACE head order differs between TorchScript and configuration")
        config["heads"] = list(heads)

    # Older interaction blocks store a scalar attribute outside state_dict().
    # Each layer can have a different value. Never fill a gap from a global default.
    if not hasattr(compiled, "interactions"):
        raise ValueError("MACE TorchScript is missing its interaction layers")
    for index, layer in compiled.interactions.named_children():
        key = f"interactions.{index}.avg_num_neighbors"
        if key in state:
            continue
        value = getattr(layer, "avg_num_neighbors", None)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"missing or invalid legacy MACE normalization {key}")
        state[key] = torch.tensor(value, dtype=torch.float64)
        source.conversion.setdefault("neighbor_attributes", []).append(key)
    return {"state_dict": state, "config": config}
