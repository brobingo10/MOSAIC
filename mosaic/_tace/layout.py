"""Structural requirements shared by the TACE replay, bulk and CUDA kernels."""

import math

import torch

from .._accelerate.angular import path_layout
from .._accelerate.operators import _local
from .periodic import check_representation


def _bands(irreps):
    return tuple((m, ir.l) for m, ir in irreps)


def _projection(op, elements):
    # lifted.Linear consumes weights in instruction order, one path per
    # output. Element projections select one row using the fixed species.
    linear = op.linear
    paths = linear.instructions
    if (
        len(paths) != len(linear.irreps_out)
        or any(p.i_in < 0 or p.i_out != k or len(p.path_shape) != 2 for k, p in enumerate(paths))
        or op.weight.shape not in ((linear.weight_numel,), (elements, linear.weight_numel))
    ):
        raise ValueError("TACE requires one linear path per output sector")


def validate(model):
    """Reject unsupported energy terms before entering the specialized derivative."""
    from tace.models import e3nnTACE
    from tace.models._e3nn.edge import Element2EdgeUpdate, NonLinearEdgeEmbedding
    from tace.models._e3nn.fused import O3ScatterTensorProduct, uuuTensorProduct
    from tace.models._e3nn.inter import CgtpInteraction
    from tace.models._e3nn.node import LinearNodeEmbedding
    from tace.models._e3nn.nonlinear import O3Gate
    from tace.models._e3nn.prod import CgtpACE
    from tace.models._e3nn.readout import ScalarReadOut
    from tace.models._e3nn.representation import Representation
    from tace.models.angular import SphericalHarmonics
    from tace.models.linear import e3nnElementLinear, e3nnLinear
    from tace.models.radial import ZBLBasis

    net = model.readout_fn
    if type(net) is not e3nnTACE:
        raise ValueError("expected the native e3nn TACE energy")
    _local(model, "tace.models.", "e3nn.")
    rep = net.representation
    cutoff = float(model.get_cutoff())
    numbers = list(map(int, model.get_torch_element().zs))
    check_representation(model)
    if (
        not math.isfinite(cutoff)
        or cutoff <= 0
        or model.get_max_neighbors() is not None
        or not numbers
        or len(set(numbers)) != len(numbers)
        or not all(1 <= z <= 118 for z in numbers)
        or numbers != net.atomic_numbers.tolist()
        or numbers != rep.atomic_numbers.tolist()
        or type(rep) is not Representation
        or type(rep.node_embedding) is not LinearNodeEmbedding
        or type(rep.o3_angular_basis) is not SphericalHarmonics
        or net.num_fidelities != 1
        or len(net.energy_readouts) != 1
        or type(net.energy_readouts[0]) is not ScalarReadOut
        or type(getattr(net, "zbl", None)) is not ZBLBasis
        or type(rep.edge_embedding) is not NonLinearEdgeEmbedding
        or any(type(u) is not Element2EdgeUpdate for u in rep.edge_updates)
        or hasattr(rep, "final_norm")
    ):
        raise ValueError(
            "requires uncapped single-fidelity TACE with fixed elemental edges, ZBL and a final energy readout"
        )

    # Gate packing groups the l=0..5 magnetic coordinates into six sets
    # of 64 copies. make_cg seeds these same 36 coordinates in parallel.
    hidden = tuple((64, l) for l in range(6))
    for k, (layer, product) in enumerate(zip(rep.interactions, rep.products, strict=True)):
        if (
            type(layer) is not CgtpInteraction
            or type(product) is not CgtpACE
            or layer.resnet_type != "BB"
            or hasattr(layer, "norm1")
            or hasattr(layer, "norm2")
            or hasattr(layer, "resnetBB") != (k > 0)
            or hasattr(layer, "resnetBA")
            or hasattr(layer, "resnetAB")
            or (k > 0 and type(layer.resnetBB) is not e3nnElementLinear)
            or type(layer.rejector) is not O3ScatterTensorProduct
            or layer.alpha.numel() != 1
            or layer.beta.numel() != 1
            or layer.scatter_norm != "no_cutoff_density"
            or hasattr(layer.rejector, "fused_tp")
            or type(layer.nonlinearity) is not O3Gate
            or _bands(layer.nonlinearity.irreps_gated) != hidden
            or layer.nonlinearity.irreps_in.dim != 2688
            or _bands(layer.linear_nonlinearity.irreps_out) != hidden
            or product.correlation != 2
            or product.use_bilinear_ace
            or product.agnostic
            or type(product.linear_up) is not torch.nn.Identity
            or hasattr(product, "shared_coefs")
            or len(product.aces) != 1
            or len(product.coefs) != 2
            or any(type(op) is not e3nnElementLinear for op in product.coefs)
            or any(
                type(op) is not e3nnLinear
                for op in (
                    layer.linear_up,
                    layer.linear_down,
                    layer.linear_nonlinearity,
                    product.linear,
                )
            )
            or _bands(product.linear.irreps_out) != (hidden[:1] if k == 4 else hidden)
        ):
            raise ValueError(
                f"unsupported TACE layer {k}. Expected 64-channel O(3) density gates and quadratic ACE."
            )
        conv = layer.rejector.tp
        paths = path_layout(conv)
        ace = product.aces[0]
        if (
            _bands(conv.irreps_in1) != (hidden if k else hidden[:1])
            or _bands(conv.irreps_in2) != tuple((1, l) for l in range(6))
            or any(ins.i_out != i for i, ins in enumerate(conv.instructions))
            or {p.source for p in paths} != set(range(len(conv.irreps_in1)))
            or type(ace) is not uuuTensorProduct
            or _bands(ace.irreps_in1) != hidden
            or _bands(ace.irreps_in2) != hidden
            or any(m != 64 for m, _ in ace.irreps_out)
            or any(p[3] != "uuu" or p[4] for p in ace.instructions)
        ):
            raise ValueError(f"incompatible TACE angular paths in layer {k}")
        projections = [layer.linear_down, layer.linear_nonlinearity, *product.coefs, product.linear]
        if k:
            projections.extend((layer.linear_up, layer.resnetBB))
        for op in projections:
            _projection(op, len(numbers))
