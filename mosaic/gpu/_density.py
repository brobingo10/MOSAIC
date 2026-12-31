"""Dimensions of the actual density MACE tape, in FP64 elements or bytes."""

from dataclasses import dataclass

import numpy as np

from ._angular import AngularPlan, layout
from ._runtime import Unavailable

_MIB = 1 << 20


class DensityPlan(AngularPlan):
    """Retain the two-layer memory estimate alongside the sender operation."""

    def __init__(self, model):
        tp = model.interactions[1].conv_tp
        paths = layout(tp)
        # Price the host probe and Python work/index tables *before* the
        # variable-width angular planner allocates them.
        probes = max((p.din + p.channels - 1) // p.channels for p in paths)
        links = sum(p.din * p.dout for p in paths)
        work = sum((p.channels * p.dout + 127) // 128 for p in paths)
        if 8 * probes * tp.irreps_in1.dim + 64 * links + 384 * work > 128 * _MIB:
            raise Unavailable("density angular index workspace")
        super().__init__(tp)
        self.density = dimensions(model)


@dataclass(frozen=True)
class Density:
    """Use the release allowances as floors. Autograd sizes are estimates."""

    fixed_bytes: int = 48 * _MIB
    edge_bytes: int = 768 << 10
    site_bytes: int = 12 * _MIB
    bond_width: int = 2048 + 5120 + 512
    history_width: int = 1024
    site_width: int = 5120 + 4 * 2048
    factor_width: int = 12 * 2048
    factor_bytes: int = _MIB

    def estimate(self, p, s):
        e = len(p.src)
        w = max(p.counts[-1])
        edges = e * 24 * self.bond_width
        joint = self.fixed_bytes + e * self.edge_bytes + p.n * self.site_bytes
        history = 24 * p.total[1] * self.history_width
        scratch = 24 * w * self.site_width + 72 * w * min(w, s.tile)
        links = 12 * int(np.asarray(p.counts[1])[p.src].sum())
        return joint, edges + history + scratch + links, history, scratch, links


def dimensions(model):
    """Price J, B, lifts, both polynomial orders and padded panel factors.

    The CUDA angular operator already tiles arbitrary uvu channels. The
    geometry reverse depends on both interactions, including the first
    sender basis even though no first-layer mixed derivative is retained.
    """
    from mosaic._omat import product_irreps

    first, last = model.interactions
    up = last.linear_up.irreps_out.dim
    messages = [layer.conv_tp.irreps_out.dim for layer in (first, last)]
    bond = sum(messages) + up
    weights = sum(layer.conv_tp.weight_numel for layer in (first, last))
    outer = sum(
        layer.conv_tp.irreps_in1.dim * layer.conv_tp.irreps_in2.dim for layer in (first, last)
    )
    feature = half = power = coupling = element = panel = 0
    for layer, product in zip((first, last), model.products, strict=True):
        # Include both the pre-projection tangent and the actual product
        # input. A residual skip need not span all magnetic components.
        skip = layer.skip_tp
        basis = product_irreps(layer)
        c = basis[0][0]
        d = max(sum(ir.dim for _, ir in rep) for rep in (basis, layer.linear.irreps_out))
        core = product.linear.irreps_in.dim
        feature = max(
            feature,
            core,
            layer.linear.irreps_out.dim,
            skip.irreps_out.dim,
            product.linear.irreps_out.dim,
        )
        # The half-Hessian keeps every ordered pair of magnetic components.
        half += core * d * d
        # Per-site panel: Hessian concatenated with all transposed Jacobians.
        panel = max(panel, c * d * d + d * core)
        for contraction in product.symmetric_contractions.contractions.children():
            for order in range(1, contraction.correlation + 1):
                u = contraction.U_tensors(order)
                coupling = max(coupling, u.numel())
                power = max(power, c * d * u.shape[-1])
        # ElementLinear uses one path at a time, after selecting the species.
        for ins in skip.instructions:
            src, _, out = ins[-1]
            element = max(element, src * out)
    width = model.products[-1].linear.irreps_out.dim
    readout = width**2
    if hasattr(model, "readouts"):
        hidden = model.readouts[-1].linear_1.irreps_out.dim
        readout += (width + 8) * hidden + 4 * len(getattr(model, "heads", ()))
    # Conservative live counts. Include symmetrized and packed U, primal,
    # adjoint and three geometry VJPs, and simultaneous Factored temporaries.
    # Keep independent floors for each phase of the qualified release path.
    return Density(
        fixed_bytes=max(Density.fixed_bytes, 4 * 8 * coupling),
        edge_bytes=max(Density.edge_bytes, 8 * (8 * (bond + weights) + 2 * outer)),
        site_bytes=max(
            Density.site_bytes, 8 * (6 * half + 2 * power + 3 * readout + 2 * element + 8 * feature)
        ),
        bond_width=max(Density.bond_width, bond),
        history_width=max(Density.history_width, up + last.skip_tp.irreps_out.dim, 2 * up),
        site_width=max(Density.site_width, max(messages) + 4 * feature),
        factor_width=max(Density.factor_width, 12 * feature),
        factor_bytes=max(Density.factor_bytes, 8 * (2 * panel + 2 * element + readout)),
    )
