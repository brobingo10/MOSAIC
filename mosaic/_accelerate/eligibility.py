"""Capabilities of the audited native adapters, separate from size heuristics."""

from enum import Enum, auto
from importlib import import_module

import numpy as np
import torch

from mosaic._portable import _SchNetStep
from mosaic._registry import ADAPTERS
from mosaic._trained import state_signature

from . import Unsupported
from .angular import path_layout
from .endpoints import angular


def _bindings(value):
    if isinstance(value, (list, tuple)):
        return tuple(map(_bindings, value))
    return id(value)


def environment(net):
    """Record ordinary configuration outside PyTorch's module ledger."""
    species = getattr(net, "species", {})
    cutoffs = getattr(net, "pair_cutoffs", None)
    # These settings can affect graph labels, fixed attributes, the
    # applicable derivative engine, or the meaning of a stored plan.
    mapping = getattr(net, "species_map", None) or {}
    cutoffs = None if cutoffs is None else np.asarray(cutoffs)
    return (
        tuple(
            _bindings(getattr(net, key, None))
            for key in ("embed", "edges", "layers", "blocks", "readout")
        ),
        getattr(net, "name", None),
        getattr(net, "cutoff", None),
        getattr(net, "depth", None),
        getattr(net, "angle_cutoff", None),
        getattr(net, "max_neighbors", None),
        getattr(net, "head", None),
        getattr(net, "head_index", None),
        tuple(getattr(net, "heads", ()) or ()),
        getattr(net, "model_key", None),
        getattr(net, "center_first", None),
        getattr(net, "requires_neighbors", None),
        getattr(net, "graph_only", None),
        getattr(net, "product_layout", None),
        getattr(net, "tile", None),
        str(getattr(net, "device", None)),
        getattr(net, "modal", None),
        tuple(sorted((getattr(getattr(net, "model", None), "modal_map", None) or {}).items()))
        if getattr(net, "name", None) == "sevennet"
        else (),
        getattr(net, "affine", False),
        getattr(net, "field_program", None),
        tuple(getattr(net, "radial_cutoffs", ())),
        tuple(sorted(species.items())),
        tuple(sorted(mapping.items())),
        None if cutoffs is None else (cutoffs.shape, cutoffs.dtype.str, cutoffs.tobytes()),
    )


def _schnet(net):
    from torch_geometric.nn.aggr import SumAggregation
    from torch_geometric.nn.models import schnet

    m = net.model
    linear = torch.nn.Linear
    okay = (
        type(m) is schnet.SchNet
        and type(m.distance_expansion) is schnet.GaussianSmearing
        and type(m.embedding) is torch.nn.Embedding
        and type(m.act) is schnet.ShiftedSoftplus
        and type(m.lin1) is linear
        and type(m.lin2) is linear
        and type(m.readout) is SumAggregation
        and (m.atomref is None or type(m.atomref) is torch.nn.Embedding)
        and m.cutoff == net.cutoff
        and m.num_interactions == net.depth
        and not m.dipole
    )
    if not okay:
        raise Unsupported("unknown additive energy")
    for layer in m.interactions:
        conv = layer.conv
        if (
            type(layer) is not schnet.InteractionBlock
            or type(conv) is not schnet.CFConv
            or type(conv.aggr_module) is not SumAggregation
            or conv.cutoff != net.cutoff
            or type(layer.act) is not schnet.ShiftedSoftplus
            or type(layer.lin) is not linear
            or type(conv.lin1) is not linear
            or type(conv.lin2) is not linear
            or type(conv.nn) is not torch.nn.Sequential
            or list(map(type, conv.nn)) != [linear, schnet.ShiftedSoftplus, linear]
            or any(
                getattr(conv, k, None)
                for k in (
                    "_propagate_forward_pre_hooks",
                    "_propagate_forward_hooks",
                    "_message_forward_pre_hooks",
                    "_message_forward_hooks",
                    "_aggregate_forward_pre_hooks",
                    "_aggregate_forward_hooks",
                )
            )
        ):
            raise Unsupported("unknown continuous-filter interaction")


def packed_layout(steps):
    """Preflight before any numerical differentiation."""
    for step in steps[1:]:
        if type(step) is not _SchNetStep:
            path_layout(angular(step).tp)


class Program(Enum):
    """Native decomposition established by check(), before layout and cost tests."""

    ANGULAR = auto()  # affine sender with a geometric tensor product
    FILTER = auto()  # affine sender with a continuous scalar filter
    FIELDS = auto()  # coupled invariant atom, edge and angle variables
    DENSITY = auto()  # MACE polynomial products, optionally density-normalized
    ACE = auto()  # native gated ACE recursion


# No inference from names, dimensions or a checkpoint-supplied flag in the
# numerical operators. Only a reviewed adapter can supply a decomposition.
PROGRAMS = {
    "nequip": Program.ANGULAR,
    "sevennet": Program.ANGULAR,
    "schnet": Program.FILTER,
    "chgnet": Program.FIELDS,
    "mattersim": Program.FIELDS,
    "mace": Program.DENSITY,
    "tace": Program.ACE,
}


def preserve_tace_graph(net, c, p):
    batch = net._batch(c.to_ase())
    src, dst = batch.edge_index.cpu().numpy()
    shifts = batch.edge_shifts.cpu().numpy()

    def labels(i, j, s):
        return sorted(map(tuple, np.column_stack((i, j, s))))

    if labels(src, dst, shifts) != labels(p.src, p.dst, p.S):
        raise ValueError("TACE used a different periodic graph")
    return batch


# Operator versions audited for these derivative laws.
QUALIFIED = {
    "nequip": (("nequip", "0.19.2"), ("e3nn", "0.6.0")),
    "sevennet": (("sevenn", "0.13.0"), ("e3nn", "0.6.0")),
    "mace": (("mace-torch", "0.3.17"), ("e3nn", "0.4.4")),
    "tace": (("tace", "0.2.0"), ("e3nn", "0.6.0")),
    "chgnet": (("chgnet", "0.4.2"),),
    "mattersim": (("mattersim", "1.1.2"),),
    "schnet": (("torch-geometric", "2.8.1"),),
}


def cuda_ifc_torch(net):
    """Additional full-build qualifications do not extend to other adapters or CPU."""
    return (
        net.name in ("mace", "nequip")
        and net.device.type == "cuda"
        and torch.__version__.split("+")[0] in ("2.9.1", "2.11.0")
    )


def check(net, *, mode=None):
    """Shared preflight for full builds, forecasts and incremental roots."""
    from importlib.metadata import PackageNotFoundError, version

    name = getattr(net, "name", None)
    if name not in QUALIFIED or type(net) is not getattr(
        import_module("mosaic." + name), ADAPTERS[name].class_name
    ):
        raise Unsupported("unreviewed adapter")
    # An explicit cover runs the requested ordinary engine on the primitive.
    # Rows use the translated graph and have their own Cartesian probe batch.
    engine = getattr(net, "engine", "auto")
    if mode != "cover" and engine != "auto" and not (mode == "rows" and engine == "graph"):
        raise Unsupported(f"requested engine {engine!r} conflicts with this acceleration method")
    if getattr(net, "row_batch", None) is not None and mode not in ("cover", "rows"):
        raise Unsupported("this acceleration method requires automatic row batching")
    if getattr(net, "mace_fast", False):
        raise Unsupported("mace_fast fixes the legacy MACE engine selection")
    if getattr(net, "convention", "native") != "native":
        raise Unsupported("this acceleration method requires native precision")
    if torch.__version__.split("+")[0] != "2.10.0" and not cuda_ifc_torch(net):
        raise Unsupported(f"unqualified PyTorch version {torch.__version__}")
    if torch.is_inference_mode_enabled() or torch.is_autocast_enabled(net.device.type):
        raise Unsupported("requires ordinary FP64 differentiation")
    if name == "schnet":
        _schnet(net)
    issue = getattr(net, "_operator_limit", None)
    if issue:
        raise Unsupported(issue)
    program = PROGRAMS[name]
    if program in (Program.ANGULAR, Program.FILTER) and (
        not net.center_first or (mode not in ("rows", "cover") and not net.affine)
    ):
        raise Unsupported("an affine center-first receiver is required")
    if program is Program.FIELDS and net.field_program != name:
        raise Unsupported("requires a native invariant program")
    token = getattr(net, "_restored", None)
    if (
        token is None
        or token != environment(net)
        or getattr(net, "_frozen", None) is None
        or net._frozen != state_signature(net.model)
    ):
        raise Unsupported("model or configuration changed since restoration")
    try:
        if any(version(p) != v for p, v in QUALIFIED[name]):
            raise Unsupported("unqualified operator version")
    except PackageNotFoundError as exc:
        raise Unsupported("missing native package metadata") from exc
