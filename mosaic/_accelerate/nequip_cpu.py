"""Active inputs and scatter for two uncoupled scalar output paths."""

import numpy as np
import torch

from mosaic._omat import ElementLinear

from . import Unsupported, cpu
from .angular import path_layout, scalar_channels
from .endpoints import angular, shared_basis

_PACKET_BYTES = 24 << 20


def _message_bytes(p, sender=320, message=192):
    # Count the lifted sender and raw message at each physical incidence.
    links = sum(p.counts[1][i] for i in p.src)
    return links * 3 * (sender + message) * 8


def prefer(p):
    """Amortize the operator probes over useful sender transport."""
    return p.depth == 2 and _message_bytes(p) >= 512 << 10


def packet(p, projected):
    """Whole receivers per call. Only the lifted input spans all senders."""
    w, v = (max(p.counts[k]) for k in (1, 2))
    size = 24 * v * (192 + projected)
    return min(
        p.n,
        max(1, _PACKET_BYTES // size),
        65536 // v,
        65536 // p.degree,
        1048576 // (p.degree * w),
    )


def work(steps, p):
    """Peak work estimate for the qualified fused two-layer program only.

    The scalar terminal layer is not a full packet of hidden vectors. Its
    raw scatter has 192 coefficients. The width after the linear projection
    is read from the trained operator, independently for each layer.
    """
    n, e = p.n, len(p.src)
    w, v = (max(p.counts[k]) for k in (1, 2))
    first, last = n * w, n * v
    ops = [angular(s) for s in steps]
    z, t = (op.down.irreps_out.dim for op in ops)
    d = 320
    # isolate() keeps both direct Jacobians, the second sender term and K.
    tape = 24 * (n + e) * (z + t + d + 3)
    raw = sum(op.down.irreps_in.dim for op in ops)
    # Charge primal and reverse intermediates and three simultaneous VJPs
    # in addition to the retained rows. The projection widths can differ.
    geometry = 8 * tape + 24 * (n + e) * raw
    # Both the old state and its lift remain live. Only one raw scatter and
    # its projection coexist with the complete direct preactivation.
    live = packet(p, t) * v
    push = 24 * (2 * first * d + last * t + live * (192 + t)) + 8 * n * d * t

    # _finish retains the gate input and concatenates either directional
    # results or explicit local derivatives. Include both parts and result.
    def finish(rows, width, x, y):
        dense = n * x * (x + y)
        explicit = 16 * dense if 3 * width > x and dense <= 2**23 else 0
        return 24 * rows * (3 * x + 2 * y) + explicit

    old = 24 * first * d
    first_gate = finish(first, w, z, d)
    last_gate = old + finish(last, v, t, 1)
    # A residual at the last gate concatenates the previous features.
    if ops[1].residual:
        last_gate = old + 24 * last * t + finish(last, v, t + d, 1)
    # Direct/shifted addresses, mixed blocks and the transposed deposit.
    grid = 72 * p.length
    kept = 2 * tape + 176 * (n + e) * w + 16 * last
    image = grid + kept + max(push, first_gate, last_gate)
    output = 3 * grid + kept + 24 * last * t
    # Bounded VJP and mixed gather tiles and a local Cartesian product.
    return max(geometry, image, output) + (64 << 20)


def _active(steps):
    """Only omit private zero rows for homogeneous endpoints on one basis."""
    if len(steps) != 2:
        raise Unsupported("requires two active steps")
    ops = [angular(s) for s in steps]
    shared_basis(ops)
    for op in ops:
        if op.up_tail or op.down_tail:
            raise Unsupported("constant suffixes require the native primal")
        if op.attribute_skip and op.embed is None:
            raise Unsupported("unqualified elemental active skip")
    return ops


def _scalar_channels(steps):
    """Qualify active inputs separately from the fixed-width C scatter."""
    try:
        last = _active(steps)[1]
        if last.attribute_skip:
            ElementLinear(last.skip)
        return scalar_channels(last.tp, path_layout(last.tp))
    except ValueError:
        return None


def narrow(steps, p, width):
    """Use the ordinary packed transport independently of the fixed C packet."""
    if p.depth != 2 or width > 320:
        return False
    channels = _scalar_channels(steps)
    if channels is None:
        return False
    s, v = channels
    # The sender can be lifted into a wider representation. Keep this
    # path within the hidden-width estimate used by the ordinary planner.
    return s + 3 * v <= width and _message_bytes(p, s + 3 * v, s + v) >= 1 << 20


def eligible(steps, p):
    """The C scatter has a fixed layout and separate padded-array bounds."""
    if p.depth != 2 or not prefer(p) or _scalar_channels(steps) != (128, 64):
        return False
    last = angular(steps[1])
    # Without a fixed skip map the scatter has to pay for setup by itself.
    if last.skip is None and _message_bytes(p) < 4 << 20:
        return False
    m = max(p.counts[1])
    return (
        1 <= p.n * m <= 65536
        and 0 < p.degree <= 65536
        and last.up.irreps_in.dim == 320
        and packet(p, last.down.irreps_out.dim) > 0
        and cpu.library() is not None
    )


def endpoints(steps, types, src, dst, r):
    """Evaluate the nonzero private inputs of the qualified interaction.

    A local input has no incoming edge. A private center has zero local
    input and a single sender. Unbiased linear maps and homogeneous skips make
    every remaining output (including the zero-input intercept) zero.
    Normalize projected senders by sender type or divide the receiver
    message by its own scalar. Pair energies retain one center per bond.
    """
    n = len(types)
    centers = torch.arange(n, n + len(src), device=types.device)
    extended = torch.cat((types, types[dst]))
    ops = dict(zip(steps, _active(steps), strict=True))
    first = ops[steps[0]]
    data, attrs = first.features(extended, torch.stack((centers, src)), r)
    cached = {k: data[k].detach() for k in (first.angular_key, first.radial_key)}

    def evaluate(step, h):
        op = ops[step]
        x = op.up(h[n:])
        if op.norm is not None or op.scale != 1.0:
            x = x * op.normalize(types[src], r)
        weights = op.radial(data[op.radial_key])
        messages = op.project(op.tp(x, data[op.angular_key], weights))
        local = op.local(h[:n], attrs[:n] if op.attribute_skip else None)
        if local is None:
            local = messages.new_zeros(n, messages.size(-1))
        pair = None
        if op.pair is not None:
            d = op.pair(dict(data, atomic_energy=h.new_zeros(len(h), 1)))
            pair = d["atomic_energy"].reshape(len(h), 1)[n:]
        return torch.cat((local, messages)), pair, cached

    return evaluate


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
def accumulate(packed, up, src, dest, slots, *, edges=slice(None)):
    # Packed already measured the actual normalized native tensor product
    # and challenged it against the uncompressed operator on every edge.
    a, b = packed.kernels
    weights = packed.weights[edges]
    scalar = a[edges, :, 0] * weights[:, :128]
    vector = b[edges, :, 0, None] * weights[:, None, 128:]
    return cpu.scatter(
        up.detach().contiguous(),
        scalar.contiguous(),
        vector.contiguous(),
        src.contiguous(),
        dest.contiguous(),
        slots,
    )


@torch.no_grad()
def transport(packed, down, p, up, src, dest, dz):
    """Scatter, project and retire a bounded packet of whole receivers."""
    width = dz.size(0) // p.n
    batch = packet(p, dz.size(-1))
    up = up.detach().contiguous()
    for lo in range(0, p.n, batch):
        hi = min(lo + batch, p.n)
        target = dz[lo * width : hi * width]
        if batch == p.n:
            out = accumulate(packed, up, src, dest, len(target))
        else:
            # Retain the original edge order at each receiver. _local
            # maps padded zero tangents to zero in the global array.
            # Keep that sentinel at zero in this tile as well.
            ids = torch.from_numpy(np.concatenate(p.edges[lo:hi]))
            cols = dest[ids]
            if lo:
                cols[cols != 0] -= lo * width
            out = accumulate(packed, up, src[ids], cols, len(target), edges=ids)
        target += down(out.flatten(0, 1)).view_as(target)
        del out
