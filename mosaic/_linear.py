"""Optional, exact linear actions for fixed-geometry affine sender messages.

The input to an action has one row per *site* and direction. Its output has
one row per local term and directed bond, in that order. Compute the endpoint
maps once per site, even when many translated neighbors share a sender.
Geometry derivatives and all mixed terms still come from the full preactivation.
"""

import torch
from torch.nn import functional as F


def _unbiased(*modules):
    return all(getattr(m, "bias", None) is None or not m.bias.numel() for m in modules)


def _nequip(step, types, edges, vectors):
    conv = step.conv
    if not _unbiased(conv.linear_1, conv.linear_2):
        return None
    attrs = step.embed({"atom_types": types})["node_attrs"]
    data = {"atom_types": types, "edge_index": edges, "edge_vectors": vectors, "node_attrs": attrs}
    for module in step.basis._modules.values():
        data = module(data)
    # Packaged models can carry an older scalar normalization. Newer
    # InteractionBlocks can normalize each atom type independently.
    if getattr(conv, "avg_num_neighbors_norm", None) is not None:
        ones = vectors.new_ones((len(types), 1))
        normalized = conv.avg_num_neighbors_norm({"atom_types": types, "node_features": ones})
        scale = normalized["node_features"][:, None, :]
    elif hasattr(conv, "scatter_norm_factor"):
        scale = conv.scatter_norm_factor
        if scale is None:
            scale = 1.0
    else:
        return None
    angular = data["edge_attrs"][:, None, :]
    weights = conv.edge_mlp(data["edge_embedding"])[:, None, :]

    def apply(t):
        up = conv.linear_1(t) * scale
        msg = conv.tp_scatter.tp(up[edges[1]], angular, weights)
        bond = conv.linear_2(msg)
        local = (
            conv.sc(t, attrs[:, None, :])
            if conv.sc is not None
            else t.new_zeros((*t.shape[:2], bond.size(2)))
        )
        return local, bond

    return apply


def _sevennet(step, types, edges, vectors):
    embed, intro, up, conv, down, _ = step.block._modules.values()
    if not _unbiased(up.linear, down.linear, getattr(intro, "linear", None)):
        return None
    if getattr(intro, "key_operand", "node_attr") != "node_attr":
        return None
    data = embed({"edge_index": edges, "edge_vec": vectors})
    angular = data[conv.key_filter][:, None, :]
    weights = conv.weight_nn(data[conv.key_weight_input])[:, None, :]
    attrs = F.one_hot(types, step.width).double()[:, None, :]

    def linear(module, t):
        # The modality is fixed, so its derivative is zero. Appending
        # one-hot values here would introduce a spurious affine offset.
        if module.num_modalities > 1:
            t = F.pad(t, (0, module.num_modalities))
        return module.linear(t)

    def apply(t):
        if hasattr(intro, "fc_tensor_product"):
            local = intro.fc_tensor_product(t, attrs)
        else:
            local = intro.linear(t)
        up_features = linear(up, t)
        msg = conv.convolution(up_features[edges[1]], angular, weights)
        return local, linear(down, msg / conv.denominator)

    return apply


def _schnet(step, types, edges, vectors):
    lengths = vectors.norm(dim=1)
    window = 0.5 * (torch.cos(lengths * torch.pi / step.cutoff) + 1.0)
    weights = step.filters(step.expansion(lengths)) * window[:, None]

    def apply(t):
        sent = F.linear(t, step.sender.weight)[edges[1]]
        bond = F.linear(sent * weights[:, None, :], step.receiver.weight)
        return t.new_zeros((*t.shape[:2], bond.size(2))), bond

    return apply


def tangent_action(step, types, edges, vectors):
    """Resolve optional accelerators for native, exported or custom receivers."""
    if callable(getattr(step, "mosaic_tangent", None)):
        return lambda t: step.mosaic_tangent(types, t, edges, vectors)
    if isinstance(step, torch.jit.ScriptModule):
        if not step._c._type().qualified_name().startswith("__torch__.mosaic._portable."):
            return None
        name = step.original_name
    elif type(step).__module__ == "mosaic._portable":
        name = type(step).__name__
    else:
        return None
    factory = {"_NQConvolution": _nequip, "_SevenStep": _sevennet, "_SchNetStep": _schnet}.get(name)
    return factory(step, types, edges, vectors) if factory else None
