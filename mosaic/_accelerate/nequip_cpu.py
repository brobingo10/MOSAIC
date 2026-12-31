"""Serial scatter for the two uncoupled scalar outputs of NequIP-S."""

import torch

from mosaic._omat import ElementLinear

from . import cpu
from .eligibility import packed_layout


def prefer(p):
    """Keep the small graph and joint paths outside the measured CPU range."""
    return (
        p.depth == 2
        and 4 <= p.n <= 8
        and 4 * p.n <= len(p.src) <= 336
        and p.degree <= 42
        and max(p.counts[2]) <= 249
    )


def eligible(steps, p):
    """Check both endpoints, uvu path order, skip, and padded work before AD."""
    if (
        p.depth != 2
        or len(steps) != 2
        or torch.get_num_threads() != 1
        or not prefer(p)
        or not hasattr(steps[1], "conv")
    ):
        return False
    conv = steps[1].conv
    # The small four-site controls benefit from the fixed receiver map.
    # There is no reproducible gain there for the scatter alone.
    if p.n == 4 and conv.sc is None:
        return False
    try:
        packed_layout(steps)
        if conv.sc is not None:
            # operators._nequip has already checked the e3nn class, including
            # private copies shipped inside a native NequIP package.
            ElementLinear(conv.sc)
    except ValueError:
        return False
    tp = conv.tp_scatter.tp

    def dims(irreps):
        return [(n, ir.dim) for n, ir in irreps]

    m = max(p.counts[1])
    return (
        1 <= p.n * m <= 65536
        and 1 <= p.n * max(p.counts[2]) <= 65536
        and 1 <= len(p.src) <= 65536
        and len(p.src) * m <= 1048576
        and dims(tp.irreps_in1) == [(128, 1), (64, 3)]
        and dims(tp.irreps_in2) == [(1, 1), (1, 3)]
        and dims(tp.irreps_out) == [(128, 1), (64, 1)]
        and [(i.i_in1, i.i_in2, i.i_out) for i in tp.instructions] == [(0, 0, 0), (1, 1, 1)]
        and cpu.library() is not None
    )


def fixed_skip(sc, attrs):
    """Contract the actual scalar attributes once per receiver and instruction.

    A NequIP embedding can be learned. It need not be a one-hot vector.
    """
    op = ElementLinear(sc)
    paths = []
    for sl, c, out, w, scale in op.paths:
        weights = (attrs @ w.transpose(0, 1)).transpose(0, 1)
        paths.append((sl, c, out, weights * scale))

    def apply(x):
        n, r, _ = x.shape
        result = [None] * len(op.widths)
        for sl, c, out, w in paths:
            v = x[:, :, sl].reshape(n, r, c, -1).transpose(2, 3).reshape(n, -1, c)
            a = torch.bmm(v, w).view(n * r, -1, w.size(-1)).transpose(1, 2).flatten(1)
            result[out] = a if result[out] is None else a + result[out]
        return op._combine(x.flatten(0, 1), result).view(n, r, -1)

    return apply


@torch.no_grad()
def accumulate(packed, up, src, dest, slots):
    # Packed already measured the actual normalized native tensor product
    # and challenged it against the uncompressed operator on every edge.
    a, b = packed.kernels
    weights = packed.weights
    scalar = a[:, :, 0] * weights[:, :128]
    vector = b[:, :, 0, None] * weights[:, None, 128:]
    return cpu.scatter(
        up.detach().contiguous(),
        scalar.contiguous(),
        vector.contiguous(),
        src.contiguous(),
        dest.contiguous(),
        slots,
    )
