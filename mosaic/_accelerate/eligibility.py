"""Capabilities of the audited native adapters, separate from size heuristics."""

from importlib import import_module

import numpy as np
import torch

from mosaic._linear import _unbiased
from mosaic._registry import ADAPTERS
from mosaic._trained import state_signature
from mosaic.checkpoints import _PINS

from . import Unsupported
from .angular import fixed_tail, path_layout


def environment(net):
    """Record ordinary configuration outside PyTorch's module ledger."""
    species = getattr(net, "species", {})
    cutoffs = getattr(net, "pair_cutoffs", None)
    # These settings can affect graph labels, fixed attributes, the
    # applicable derivative engine, or the meaning of a stored plan.
    mapping = getattr(net, "species_map", None) or {}
    cutoffs = None if cutoffs is None else np.asarray(cutoffs)
    return (
        getattr(net, "sha256", None),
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
        if hasattr(step, "conv"):
            conv = step.conv
            if not _unbiased(conv.linear_1, conv.linear_2) or (
                getattr(conv, "avg_num_neighbors_norm", None) is None
                and not hasattr(conv, "scatter_norm_factor")
            ):
                raise Unsupported("unknown angular endpoint")
            path_layout(conv.tp_scatter.tp)
        elif hasattr(step, "block"):
            _, intro, up, conv, down, _ = step.block
            fixed_tail(up, step.modal, step.nmodal)
            fixed_tail(down, step.modal, step.nmodal)
            if (
                not _unbiased(up.linear, down.linear, getattr(intro, "linear", None))
                or getattr(intro, "key_operand", "node_attr") != "node_attr"
            ):
                raise Unsupported("biased or unqualified endpoint")
            path_layout(conv.convolution)
        elif not hasattr(step, "sender"):
            raise Unsupported("unknown packed action")


def preserve_tace_graph(net, c, p):
    batch = net._batch(c.to_ase())
    src, dst = batch.edge_index.cpu().numpy()
    shifts = batch.edge_shifts.cpu().numpy()

    def labels(i, j, s):
        return sorted(map(tuple, np.column_stack((i, j, s))))

    if labels(src, dst, shifts) != labels(p.src, p.dst, p.S):
        raise ValueError("TACE used a different periodic graph")
    return batch


# Explicit catalog. A new checkpoint trust pin is never a new derivative law.
QUALIFIED = {
    "nequip": (("nequip", "0.19.2"), ("e3nn", "0.6.0")),
    "sevennet": (("sevenn", "0.13.0"), ("e3nn", "0.6.0")),
    "mace": (("mace-torch", "0.3.17"), ("e3nn", "0.4.4")),
    "tace": (("tace", "0.2.0"), ("e3nn", "0.6.0")),
    "chgnet": (("chgnet", "0.4.2"),),
    "mattersim": (("mattersim", "1.1.2"),),
    "schnet": (("torch-geometric", "2.8.1"),),
}
MODELS = {
    "NequIP-OAM-S",
    "NequIP-OAM-M",
    "NequIP-OAM-L",
    "SevenNet-0 (11Jul2024)",
    "CHGNet-0.3.0",
    "MatterSim-v1.0.0-5M",
    "MACE-OMAT-0-medium",
    "TACE-OAM-L",
}


def check(net):
    """Shared preflight for full builds, forecasts and incremental roots."""
    from importlib.metadata import PackageNotFoundError, version

    name = getattr(net, "name", None)
    if name not in QUALIFIED or type(net) is not getattr(
        import_module("mosaic." + name), ADAPTERS[name].class_name
    ):
        raise Unsupported("unreviewed adapter")
    if (
        getattr(net, "engine", "auto") != "auto"
        or getattr(net, "row_batch", None) is not None
        or getattr(net, "mace_fast", False)
        or getattr(net, "convention", "native") != "native"
    ):
        raise Unsupported(
            "preserve explicit derivative settings. For acceleration use engine='auto', "
            "automatic batching, native precision and no mace_fast flag."
        )
    if torch.__version__.split("+")[0] != "2.10.0":
        raise Unsupported("unqualified PyTorch version")
    if torch.is_inference_mode_enabled() or torch.is_autocast_enabled(net.device.type):
        raise Unsupported("requires ordinary FP64 differentiation")
    if name != "schnet" and (
        getattr(net, "digest_kind", "file") != "file" or _PINS[name].get(net.sha256) not in MODELS
    ):
        raise Unsupported("no qualified checkpoint for this derivative")
    if name == "schnet":
        _schnet(net)
    if name == "sevennet" and net.modal is not None:
        raise Unsupported("unqualified fidelity")
    if name in ("nequip", "sevennet", "schnet") and not (net.affine and net.center_first):
        raise Unsupported("an affine center-first receiver is required")
    if name in ("chgnet", "mattersim") and net.field_program != name:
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
