"""Two density interactions with one native angular/radial derivative graph.

The geometry is common to both layers. Only the cotangents of its narrow
outputs are independent leaves. The sender variation remains a separate
argument of the second tensor product.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
from math import isfinite

import torch

from mosaic import _omat
from mosaic._tace.angular import channel_back

from . import Unsupported
from .angular import path_layout


@dataclass(frozen=True)
class Layout:
    """One weight vector per uvu path, in output order."""

    inputs: int
    outputs: int
    channels: int
    paths: tuple


def layout(tp):
    paths = path_layout(tp)
    c = paths[0].channels
    u, v = (
        tuple(accumulate((ir.dim for _, ir in irreps), initial=0))
        for irreps in (tp.irreps_in1, tp.irreps_out)
    )
    if (
        u[-1] > c
        or any(m != c for m, _ in tp.irreps_in1)
        or any(m != 1 for m, _ in tp.irreps_in2)
        or any(p.dout > 9 for p in paths)
        or any(not isfinite(float(ins.path_weight)) for ins in tp.instructions)
        or any(p.channels != c or p.weight.start != i * c for i, p in enumerate(paths))
        or {p.source for p in paths} != set(range(len(u) - 1))
    ):
        raise Unsupported("unsupported density tensor product layout")
    bounds = tuple((u[p.source], u[p.source + 1], v[i], v[i + 1]) for i, p in enumerate(paths))
    return Layout(u[-1], v[-1], c, bounds)


@torch.no_grad()
def coefficients(tp, plan, angular, da):
    """Measure the linear angular coefficients, including path normalization.

    Each independent multiplicity channel probes one sender component.
    The same operator then acts on the value and all three derivatives.
    """
    c, u, v = plan.channels, plan.inputs, plan.outputs
    width = tp.irreps_in2.dim
    if angular.shape != (len(da), width) or da.shape[1:] != (3, width):
        raise ValueError("inconsistent MACE angular coordinates")
    basis = torch.eye(width, dtype=angular.dtype, device=angular.device)
    unit = torch.eye(c, u, dtype=angular.dtype, device=angular.device)
    sender = channel_back(unit[None], tp.irreps_in1)
    raw = tp(sender.expand(width, -1), basis, basis.new_ones(width, tp.weight_numel))
    maps = _omat.channels(raw, tp.irreps_out, c)[:, :u].reshape(width, u * v)
    variations = torch.cat((angular[:, None], da), 1)
    return (variations @ maps).reshape(len(da), 4, u, v)


@torch.no_grad()
def contract(plan, x, g, w, dw, maps, *, mixed):
    """Per path, form the message J, mixed sender B, and ordered A-W term L."""
    e, c = len(x), plan.channels
    J = x.new_empty(e, 3, g.size(1))
    B = x.new_zeros(e, 3, x.size(1)) if mixed else None
    L = x.new_zeros(e, 3, 3)
    for p, (u0, u1, v0, v1) in enumerate(plan.paths):
        d, q = u1 - u0, v1 - v0
        src, dst = slice(c * u0, c * u1), slice(c * v0, c * v1)
        A = maps[:, :, u0:u1, v0:v1]
        X = x[:, src].reshape(e, c, d)
        G = g[:, dst].reshape(e, c, q)
        R = w[:, p * c : (p + 1) * c, None]
        dr = dw[:, :, p * c : (p + 1) * c, None]
        # (X A) W' and (X A') W. Contract channels after both terms.
        XA = X[:, None] @ A
        out = J[:, :, dst].view(e, 3, c, q)
        out.copy_(XA[:, 1:] * R[:, None])
        out.addcmul_(XA[:, :1], dr)
        if mixed:
            GA = G[:, None] @ A.mT
            grad = B[:, :, src].view(e, 3, c, d)
            grad.addcmul_(GA[:, 1:], R[:, None])
            grad.addcmul_(GA[:, :1], dr)
        L.baddbmm_((XA[:, 1:] * G[:, None]).sum(-1), dr.squeeze(-1).mT)
    return J, B, L


@dataclass(frozen=True)
class Split:
    plans: tuple
    contraction: object = contract

    def __call__(self, layers, grads, dst, angular):
        # Autograd accumulated the two angular cotangents in the original
        # periodic energy reverse, including the second layer's sender path.
        left, right = layers
        if left.r is not right.r or right.pair is not None:
            raise ValueError("expected shared two-layer MACE geometry")
        targets = (angular, left.weights, left.rho, right.weights, right.rho)
        leaves = tuple(
            a.detach().requires_grad_()
            for a in (
                grads[angular],
                grads[left.weights],
                grads[left.d][dst],
                grads[right.weights],
                grads[right.d][dst],
            )
        )
        (dr,) = torch.autograd.grad(
            (*targets, left.pair), left.r, (*leaves, grads[left.pair]), create_graph=True
        )
        _omat.check(dr, grads[left.r])
        derivative = _omat.ordinary if dr.is_cuda else _omat.grouped_grad
        da, du, left.D, dv, right.D, K = derivative(dr, (*leaves, left.r))
        for lr, dw, plan in zip(layers, (du, dv), self.plans, strict=True):
            lr.weights = lr.weights.detach()
            A = coefficients(lr.layer.conv_tp, plan, lr.angular, da)
            lr.J, lr.B, L = self.contraction(
                plan,
                lr.x.detach().contiguous(),
                grads[lr.total][dst],
                lr.weights.contiguous(),
                dw,
                A,
                mixed=bool(lr.k),
            )
            # The narrow graph sees A'' and W'', but neither mixed order.
            K = K + L + L.mT
            _omat.local_hessian(lr, grads)
        _omat.check(K, K.mT)
        return K


def layouts(net, p):
    """Call after the existing native operator and density qualifications."""
    plans = tuple(layout(layer.conv_tp) for layer in net.model.interactions)
    if (
        p.depth != 2
        or not len(p.src)
        or [(s.channels, s.inputs, s.outputs, len(s.paths)) for s in plans]
        != [(128, 1, 16, 4), (128, 4, 40, 10)]
        or any(op.conv_tp.irreps_in2.dim != 16 for op in net.model.interactions)
        or len(p.src) > 4096
    ):
        raise Unsupported("unqualified split layout or edge count")
    return plans


def prepare(net, p):
    if net.device.type != "cpu":
        raise Unsupported("expected a CPU split tape")
    return Split(layouts(net, p))


def select(net, p, numbers):
    """Only small-degree, two-step cells in the measured one-thread range."""
    from . import cpu
    from .mace_projection import compose

    if (
        torch.get_num_threads() != 1
        or net.product_layout == "portable"
        or p.depth != 2
        or not 2 <= p.n <= 84
        # The measured strips have two ends. A regular four-neighbour
        # graph has no such deficit and keeps the ordinary OMAT decision.
        or not 3 * p.n <= len(p.src) <= 4 * p.n - 2
        or p.degree > 4
        or max(p.counts[2]) > 13
        or p.length > 500000
    ):
        raise Unsupported("retain the native polynomial kernel")

    plan = prepare(net, p)
    if cpu.library() is None:
        return plan, None, {"edge_derivatives": "torch"}

    plan = Split(plan.plans, cpu.split)
    details = {"edge_derivatives": "cpu"}
    batches = None
    # Sites in a first-layer panel must agree in species and slot count.
    # Keep the second layer serial. Only the first can compose fixed maps.
    if p.n >= 12 and len(set(numbers)) <= 2:
        sizes = Counter(zip(p.counts[1], numbers, strict=True))
        if 2 * sum(n - n % 4 for n in sizes.values()) >= p.n:
            try:
                batch = compose(net.model.interactions[0], 4)
            except Unsupported:
                pass
            else:
                batches = (batch, None)
                details.update(site_batch=4, site_layers=[1], site_variant="composed")
    return plan, batches, details
