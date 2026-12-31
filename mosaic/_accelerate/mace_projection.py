"""First-layer composition on a qualified fixed-element MACE projection."""

from dataclasses import dataclass
from math import isfinite

import torch

from mosaic import _omat

from . import Unsupported


@dataclass(frozen=True)
class Batch:
    size: int
    scales: tuple = ()

    def __post_init__(self):
        if type(self.size) is not int or not 1 <= self.size <= 16 or len(self.scales) not in (0, 4):
            raise ValueError("invalid density receiver group")


def compose(layer, size):
    """Only four ordered, unbiased 128 by 128 channel maps can be composed."""
    op = layer.linear
    expected = [(128, l, (-1) ** l) for l in range(4)]

    def signature(irreps):
        return [(m, getattr(ir, "l", None), getattr(ir, "p", None)) for m, ir in irreps]

    if (
        isinstance(op, torch.jit.ScriptModule)
        or not getattr(op, "shared_weights", False)
        or not getattr(op, "internal_weights", False)
        or not hasattr(op, "instructions")
        or len(op.instructions) != 4
        or signature(op.irreps_in) != expected
        or signature(op.irreps_out) != expected
        or op.weight.numel() != 4 * 128**2
        or getattr(op, "bias", None) is None
        or op.bias.numel()
        or signature(layer.skip_tp.irreps_in1) != expected
        or signature(layer.skip_tp.irreps_out) != expected
    ):
        raise Unsupported("unqualified first-layer density projection")
    skip = _omat.ElementLinear(layer.skip_tp)
    if len(skip.paths) != 4:
        raise Unsupported("expected one elemental map per sector")
    scales = []
    for i, (ins, path) in enumerate(zip(op.instructions, skip.paths, strict=True)):
        sl, width, out, w, scale = path
        if (
            len(ins) != 4
            or ins[0] != i
            or ins[1] != i
            or tuple(ins[2]) != (128, 128)
            or not isfinite(ins[3])
            or not isfinite(scale)
            or sl != slice(128 * i**2, 128 * (i + 1) ** 2)
            or width != 128
            or out != i
            or w.shape[1:] != (128, 128)
        ):
            raise Unsupported("incompatible linear and elemental projections")
        scales.append(ins[3])
    return Batch(size, tuple(scales))


class Projection:
    """Apply the composed map in the primal tangent and the original one in the dual.

    All maps are fresh for this one build. The normalization Hessian needs
    the adjoint before the elemental transform, even for a scalar irrep.
    """

    def __init__(self, lr, scales):
        weights = lr.layer.linear.weight.reshape(4, 128, 128)
        self.blocks = tuple(w * s for w, s in zip(weights, scales, strict=True))
        self.products = {}

    def __call__(self, jet, lr, ids, msg, rho):
        kind = int(jet.attrs[ids[0]].argmax())
        if kind not in self.products:
            paths = []
            for M, (_, _, _, raw, scale) in zip(self.blocks, lr.skip.paths, strict=True):
                S = raw[kind] * scale
                paths.append((M @ S, S, M))
            self.products[kind] = paths

        n, r, _ = msg.shape
        z, d, adj = lr.z[ids], lr.d[ids, None, :], lr.az[ids]
        f = msg.new_empty(n, r, 128, 16)
        dual = torch.empty_like(adj)
        for i, (P, S, M) in enumerate(self.products[kind]):
            width = 2 * i + 1
            sl = slice(128 * i**2, 128 * (i + 1) ** 2)
            a = S.T @ z[:, sl].view(n, 128, width)
            dual[:, sl].view(n, 128, width).copy_(M @ adj[:, sl].view(n, 128, width))
            panel = msg[:, :, sl].view(n, r, 128, width).transpose(2, 3).reshape(-1, 128)
            delta = (P.T @ panel.T).T.view(n, r, width, 128).transpose(2, 3)
            out = f[:, :, :, i**2 : (i + 1) ** 2]
            out.copy_(delta).addcmul_(rho.unsqueeze(-1), a[:, None], value=-1)
        f.div_(d[..., None])
        term = torch.bmm(msg, dual.unsqueeze(-1)) - rho * (z * adj).sum(-1)[:, None, None]
        return f, term * (-2 / d)
