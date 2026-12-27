"""Eligibility, immutable-model contract and explicit space limits."""

from __future__ import annotations

import hashlib
from importlib import import_module
from importlib.metadata import version
from itertools import chain

import numpy as np
import torch

from mosaic import _omat
from mosaic._registry import ADAPTERS
from mosaic.checkpoints import NEQUIP, OMAT_MEDIUM, SEVENNET

from . import masked, omat
from .changes import Unsupported

PINS = {
    "mace": OMAT_MEDIUM,
    "nequip": next(k for k, v in NEQUIP.items() if v == "NequIP-OAM-S"),
    "sevennet": next(k for k, v in SEVENNET.items() if v == "SevenNet-0 (11Jul2024)"),
}


def _signature(item):
    if isinstance(item, (tuple, list)):
        return tuple(_signature(v) for v in item)
    if isinstance(item, dict):
        return tuple((k, _signature(v)) for k, v in item.items())
    if isinstance(item, torch.Tensor):
        return (
            id(item),
            item._version,
            item.dtype,
            item.device,
            item.shape,
            item.data_ptr(),
            item.requires_grad,
        )
    if isinstance(item, (int, float, str, bool, type(None), torch.dtype)):
        return item
    return type(item), id(item)


def _attributes(net):
    cuts = getattr(net, "pair_cutoffs", None)
    # state_signature covers module/parameter identity and version counters.
    # These additional fields live outside the named tensor state.
    scalar = (str, bool, int, float, type(None), torch.Tensor, torch.dtype)
    constants = tuple(
        tuple(
            (k, _signature(v))
            for k, v in vars(m).items()
            if not k.startswith("_") and isinstance(v, scalar)
        )
        for m in net.model.modules()
    )
    program = tuple(
        _signature(getattr(net, key, None))
        for key in (
            "layers",
            "blocks",
            "readout",
            "embed",
            "edges",
            "species_map",
            "type_cutoffs",
            "converted",
            "source",
        )
    )
    identifiers = tuple(
        getattr(net, key, None)
        for key in (
            "name",
            "engine",
            "row_batch",
            "tile",
            "head",
            "head_index",
            "modal",
            "cutoff",
            "depth",
            "center_first",
            "angle_cutoff",
            "max_neighbors",
            "requires_neighbors",
            "affine",
            "model_key",
            "product_layout",
            "digest_kind",
            "sha256",
            "device",
            "mace_fast",
        )
    )
    return (
        type(net),
        id(net),
        id(net.model),
        program,
        identifiers,
        tuple(sorted(net.species.items())),
        tuple(getattr(net, "heads", ())),
        tuple(net.radial_cutoffs),
        None if cuts is None else (cuts.shape, cuts.dtype.str, cuts.tobytes()),
        constants,
    )


def eligible(net):
    name = getattr(net, "name", None)
    if name not in PINS:
        raise Unsupported("no qualified incremental kernel for this adapter")
    expected = getattr(import_module("mosaic." + name), ADAPTERS[name].class_name)
    if type(net) is not expected or net.digest_kind != "file" or net.sha256 != PINS[name]:
        raise Unsupported("requires a qualified native file and adapter")
    from mosaic._accelerate import Unsupported as Ineligible
    from mosaic._accelerate.eligibility import check

    try:
        check(net)
    except Ineligible as exc:
        raise Unsupported(str(exc)) from exc
    policy = net._policy
    if policy is not None and (policy.limited or policy.mode != "auto"):
        raise Unsupported("cache requires unconstrained auto or off full builds")
    if name == "nequip" and (
        not net.affine or not net.center_first or net.depth != 2 or net.cutoff != 4.5
    ):
        raise Unsupported("requires the checked two-layer NequIP-S graph")
    if name == "sevennet" and (
        not net.affine
        or not net.center_first
        or net.depth != 5
        or net.cutoff != 5.0
        or net.modal is not None
    ):
        raise Unsupported("requires the checked five-layer SevenNet-0 graph")
    if net.device.type not in ("cpu", "cuda") or net.engine != "auto" or net.row_batch is not None:
        raise Unsupported("requires native CPU or CUDA, engine='auto' and automatic row batching")
    if torch.is_inference_mode_enabled() or torch.is_autocast_enabled(net.device.type):
        raise Unsupported("requires standard FP64 differentiation")
    if torch.__version__.split("+")[0] != "2.10.0" or not net._intact():
        raise Unsupported("unqualified torch version or changed model")
    dev = net.device
    if dev.type == "cuda" and (
        dev.index is None
        or torch.cuda.get_device_capability(dev) != (12, 0)
        or torch.version.cuda != "12.8"
        or torch.cuda.current_device() != dev.index
    ):
        raise Unsupported("use an explicit qualified current CUDA device index")
    if any(t.device != dev for t in (*net.model.parameters(), *net.model.buffers())):
        raise Unsupported("model device mismatch")
    return _attributes(net)


def ensure_current(net, token):
    if eligible(net) != token:
        raise Unsupported("backend configuration changed since cache construction")


def weight_digest(net):
    """Catch writes through raw storage, which need not bump torch versions.

    The immutable-model contract still forbids concurrent mutation. Storage
    reads are synchronous, including transfers from a pinned CUDA device.
    """
    result = hashlib.sha256()
    for name, module in net.model.named_modules():
        tensors = chain(
            module.named_parameters(recurse=False),
            module.named_buffers(recurse=False),
            (
                (k, v)
                for k, v in vars(module).items()
                if isinstance(v, torch.Tensor) and not k.startswith("_")
            ),
        )
        for key, t in tensors:
            if t.layout != torch.strided:
                raise Unsupported("non-strided model tensor")
            result.update(repr((name, key, t.dtype, tuple(t.size()), t.stride())).encode("utf8"))
            # Flatten before viewing scalar or zero-length tensors as bytes.
            data = t.detach().reshape(-1).contiguous().cpu().numpy()
            if data.nbytes:
                result.update(memoryview(data).cast("B"))
    return result.hexdigest()


def description(net):
    return dict(
        net.describe(),
        versions={
            pkg: version(pkg)
            for pkg in (*net.packages, *net.dependencies, "torch", "ase", "matscipy")
        },
        dtype="float64",
        device=str(net.device),
        tile=net.tile,
    )


def check_reference(net, fc, info, *, trusted=False):
    """Necessary provenance checks. A digest does not prove a table's contents."""
    for field, expected in info.items():
        if field not in fc.metadata or fc.metadata[field] != expected:
            raise ValueError(f"reference metadata mismatch: {field}")
    engines = ("omat",) if net.name == "mace" else ("edge", "graph", "grouped")
    if not trusted:
        engines += ("joint", "point", "packed", "cover", "gpu-" + net.name)
    if fc.metadata.get("engine") not in engines:
        raise ValueError("expected a complete native release calculation")
    if fc.reciprocity >= 1.0e-8 or fc.asr >= 1.0e-8:
        raise ValueError("reference raw residual exceeds the qualification gate")
    if fc.forces is None or "energy_eV" not in fc.metadata:
        raise ValueError("reference needs energy and forces")
    energy = fc.metadata["energy_eV"]
    if (
        type(energy) not in (float, int)
        or not np.isfinite(energy)
        or not np.isfinite(fc.forces).all()
    ):
        raise ValueError("invalid energy or forces")


def compare_reference(old, fresh):
    """Reject inconsistent claims. Only the independent fresh result is retained."""
    if not np.array_equal(old.R, fresh.R):
        raise ValueError("reference images differ from a fresh build")
    n = len(old.crystal)
    error = {
        "energy": abs(old.metadata["energy_eV"] - fresh.metadata["energy_eV"]),
        "force": float(np.abs(old.forces - fresh.forces).max()),
        "block": 0.0,
    }
    for a, b in zip(old.B, fresh.B, strict=True):
        x, y = (np.any(v.reshape(n, 3, n, 3) != 0.0, axis=(1, 3)) for v in (a, b))
        if not np.array_equal(x, y):
            raise ValueError("reference labels differ from a fresh build")
        diff = float(np.abs(a - b).max())
        if not np.isfinite(diff):
            raise ValueError("nonfinite difference from a fresh build")
        error["block"] = max(error["block"], diff)
    if not all(0.0 <= v < 1.0e-8 for v in error.values()):
        raise ValueError(f"reference differs from a fresh build: {error}")
    return error


def _root_bytes(count):
    return 8 + count * 56 + count * count * 72


def _derivatives(frame, roots, centers):
    sizes = frame.plan.counts[-1]
    return sum(_root_bytes(sizes[frame.index[u]]) for u in roots) + sum(
        omat.jet_bytes(len(frame.edges[u])) for u in centers
    )


def active_budget(old, frame, edit, roots, bank, budget, info):
    """Bound the old bank and the new working derivative set independently.

    An old jet is necessary only for a missing old term or as a valid input
    to the new objective. Forget unrelated old data on overflow. No partial
    root or low-rank representation is substituted to meet a byte limit.
    """
    if max(old.derivative_bound, frame.derivative_bound) <= budget:
        return None
    before = old.index.keys() & edit.roots
    after = frame.index.keys() & edit.roots
    old_first, new_first = set(), set()
    if frame.model.name == "mace" and frame.model.device.type == "cpu":
        new_first = frame.predecessors(after)
        old_first = old.predecessors(before - roots.keys())
        old_first |= (new_first - edit.forward[1]) & bank.keys()
    old_bytes = _derivatives(old, before, old_first)
    new_bytes = _derivatives(frame, after, new_first)
    projected = _derivatives(old, before | roots.keys(), old_first | bank.keys())
    info["working"] = {
        "old_bytes": old_bytes,
        "new_bytes": new_bytes,
        "untrimmed_bytes": projected,
        "dropped_roots": 0,
        "dropped_first": 0,
    }
    if max(old_bytes, new_bytes) > budget:
        raise Unsupported("active derivative payload would exceed budget")
    if projected > budget:
        info["working"].update(
            dropped_roots=len(roots.keys() - before), dropped_first=len(bank.keys() - old_first)
        )
        return before, old_first
    return None


def check_frame(frame, budget, aggregate=False, lazy=False):
    """Conservative eligibility before storing first and final derivative arrays."""
    p, net = frame.plan, frame.model
    if not all(map(len, p.edges)):
        raise Unsupported("empty receiver")
    if net.name == "mace":
        reason = _omat.ineligible(net, p)
        if reason:
            raise Unsupported(reason)
    if p.degree > 12 or max(p.counts[-1]) > 128:
        raise Unsupported("degree or lifted root exceeds the validated storage regime")
    if aggregate:
        masked.check(frame)
    jets = (
        sum(omat.jet_bytes(len(e)) for e in p.edges)
        if not aggregate and net.name == "mace" and net.device.type == "cpu"
        else 0
    )
    roots = sum(map(_root_bytes, p.counts[-1]))
    if aggregate:
        # One old compact partial. Each arc can come from at least one
        # root slot pair. Each stores two indices, three shifts and a block.
        roots = 8 + 32 * p.n + 112 * sum(s * s for s in p.counts[-1])
    frame.derivative_bound = jets + roots
    if not lazy and frame.derivative_bound > budget:
        raise Unsupported("derivative payload would exceed budget")
    return {"jets_bound": jets, "roots_bound": roots}
