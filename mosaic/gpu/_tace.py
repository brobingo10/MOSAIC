"""Pinned 64-channel TACE. One-shot joint jet, receiver tiles and skip reuse.

The gate has six specific vector widths and a fixed 384-channel scalar input.
It is never dispatched on the basis of a generic uvu match alone.
"""

import numpy as np
import torch

from mosaic._tace import lifted as li
from mosaic._tace.angular import channel_back
from mosaic._tace.linearize import channels, require

from ._images import Grid, Links
from ._runtime import module


class DensityGate:
    def __init__(self, lr):
        self.device = lr.z.device
        self.n = n = len(lr.z)
        a, b, *w = lr.gate
        if (
            not lr.z.is_cuda
            or lr.z.shape != (n, 2688)
            or lr.az.shape != lr.z.shape
            or lr.d.numel() != n
            or a.shape != (2304,)
            or b.shape != a.shape
            or a.dtype != torch.long
            or b.dtype != torch.long
            or len(w) != 4
            or any(v.shape != (n, 2304) for v in w)
        ):
            raise ValueError("unexpected TACE dimensions")
        values = (lr.z, lr.az, lr.d, *w)
        if any(t.device != self.device for t in (*values, a, b)) or any(
            t.dtype != torch.float64 for t in values
        ):
            raise ValueError("mixed precision or device")
        # Establish index bounds and shared scalar groups before any device launch.
        ai, bi = a.cpu().numpy(), b.cpu().numpy()
        sizes = np.repeat(np.arange(1, 12, 2), 64)
        offsets = np.r_[0, np.cumsum(sizes[:-1])]
        scalar = ai[offsets]
        if not (
            np.array_equal(np.repeat(scalar, sizes), ai)
            and np.array_equal(np.sort(np.r_[scalar, bi]), np.arange(2688))
        ):
            raise ValueError("unexpected gate permutation")
        self.scale = tuple(v.contiguous() for v in values[:3])
        self.ids = tuple(t.to(torch.int32).contiguous() for t in (a, b))
        self.weights = tuple(v.contiguous() for v in w)

    def __call__(self, i, dm, dd):
        """Pass i=None for a packed wave tile with site as the inner row index."""
        n = len(dm)
        if (
            (i is not None and not 0 <= i < self.n)
            or (i is None and n % self.n)
            or not 0 < n < 2**31 // 2688
            or dm.shape != (n, 2688)
            or dd.shape != (n, 1)
            or any(
                t.dtype != torch.float64 or t.device != self.device or not t.is_contiguous()
                for t in (dm, dd)
            )
        ):
            raise ValueError("need contiguous FP64 tangents on the selected GPU")
        out = dm.new_empty(n, 2304)
        left = dm.new_empty(n, 385)
        right = torch.empty_like(left)
        sites = self.n if i is None else 1
        ix = slice(None) if i is None else i
        module("gate.cu").launch(
            "density_gate",
            (n, 1, 1),
            (384, 1, 1),
            dm,
            dd,
            *(t[ix] for t in self.scale),
            *self.ids,
            *(v[ix] for v in self.weights),
            out,
            left,
            right,
            sites,
        )
        return out, left, right


GENERAL = 1 + 6 * 64


def site(head, lr, proj, i, dm, dd, skip, P, Q, pack):
    """Write each tile in the final Gram layout, including the reverse factors."""
    dg, a0, b0 = head(i, dm, dd)
    P[:, :GENERAL] = a0
    Q[:, :GENERAL] = b0
    da = proj["mix"](dg)
    del dg
    op = lr.prod.aces[0]
    a = channels(da, op.irreps_in1).transpose(0, 1)
    end = GENERAL + da.size(1)
    P[:, GENERAL:end] = da
    Q[:, GENERAL:end] = channel_back((a @ lr.ace[1][i]).transpose(0, 1), op.irreps_in1)
    q = channel_back((a @ lr.ace[0][i]).transpose(0, 1), op.irreps_out)
    h = proj["out"](proj["first"](da) + proj["second"](q))
    if skip is not None:
        h[: len(skip)] += skip
    if lr.last:
        P[:, end : end + h.size(1)] = h
        Q[:, end : end + h.size(1)] = h @ lr.readout_K[i]
        end += h.size(1)
    if pack:
        P[:, end : end + GENERAL] = b0
        Q[:, end : end + GENERAL] = a0
        Q[:, :GENERAL].mul_(0.5)
        Q[:, end : end + GENERAL].mul_(0.5)
        end += GENERAL
        P[:, end:].zero_()
        Q[:, end:].zero_()
    require(0 <= P.size(1) - end < 16, "unexpected TACE column count")
    return h


def _routes(p, k, i, mapped, dev):
    sizes = np.array([len(a) for a in mapped])
    edges = np.repeat(p.edges[i], sizes)
    starts = np.repeat(sizes.cumsum() - sizes, sizes)
    rows = p.cuts[k - 1][p.src[edges]] + np.arange(len(edges)) - starts
    return Links(
        edges, rows, np.concatenate(mapped), (len(p.src), p.total[k - 1], p.counts[k][i]), dev
    )


def _products(acc, left, right, P, Q, rows):
    n = len(left)
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        product = P[3 * lo : 3 * hi] @ Q[3 * lo :].T
        size = 3 * (hi - lo)
        acc.add(left[lo:hi], right[lo:hi], product[:, :size])
        if hi < n:
            acc.add(left[lo:hi], right[hi:], product[:, size:], 2.0)
        del product


def _buffers(jet, p, k, skip):
    if k == p.depth:
        return None, None
    # The previous residual buffer was sized for this layer's expanded cuts.
    sender = jet.r.new_empty(p.total[k], 3, 2304) if k == 1 else skip
    require(sender.shape == (p.total[k], 3, 2304), "skip capacity")
    size = p.total[k + 1] if k < 4 else p.total[k]
    residual = jet.r.new_empty(size, 3, 2304 if k < 4 else 64)
    return sender, residual


def _layer(jet, p, k, op, prev, skip, acc, tile, rows):
    lr = jet.layers[k - 1]
    for hess in (lr.ace[1], lr.readout_K) if lr.last else (lr.ace[1],):
        require(bool((hess - hess.mT).abs().amax() < 1.0e-10), "local Hessian asymmetry")
    if k > 1:
        # Long 2304-channel mixed products reuse the previous matrix for all
        # outgoing edges of a sender. Preserve the TACE endpoint convention.
        acc.mixed(jet, k, prev)
        bound = op.bind(lr.angular, lr.weights)
        raw = jet.r.new_empty(min(tile, max(p.counts[k])), 3, op.fout)
    del lr.B, lr.weights, lr.angular
    linear = li.matrices(jet, lr, k, torch.float64)
    head = DensityGate(lr)
    nxt, residuals = _buffers(jet, p, k, skip)
    reverse = 1 < k < p.depth
    width = GENERAL + 64 * 36 + (lr.readout_K.size(2) if lr.last else 0)
    for i in reversed(range(p.n)) if reverse else range(p.n):
        col, mapped = p.gather(k, i)
        if k > 1:
            route = _routes(p, k, i, mapped, jet.device)
        a, b = p.cuts[k][i : i + 2]
        ra, rb = p.cuts[k - 1][i : i + 2]
        require(not reverse or (a >= ra and b - a >= rb - ra), "nonmonotone support")
        geo = li.direct_part(lr, i, p.edges[i], col, torch.float64)
        proj = linear[i]
        s = int(b - a)
        pack = s > rows
        columns = ((width + GENERAL + 15) // 16) * 16 if pack else width
        P = jet.r.new_empty(3 * s, columns)
        Q = torch.empty_like(P)
        starts = range(0, s, tile)
        for lo in reversed(starts) if reverse else starts:
            hi = min(s, lo + tile)
            if k > 1:
                block = raw[: hi - lo].zero_()
                bound.add(prev, route, block, first=lo)
                dm = proj["down"](block.flatten(0, 1))
                residual = skip[ra + lo : min(rb, ra + hi)].flatten(0, 1)
            else:
                dm = jet.r.new_zeros((3 * (hi - lo), lr.J.size(-1)))
                residual = None
            dd = dm.new_zeros(len(dm), 1)
            if lo < len(geo):
                m = geo[lo:hi].flatten(0, 1)
                dm[: len(m)] += m[:, :-1]
                dd[: len(m)] = m[:, -1:]
                del m
            v = slice(3 * lo, 3 * hi)
            h = site(head, lr, proj, i, dm, dd, residual, P[v], Q[v], pack)
            del dm, dd, residual
            if nxt is not None:
                nxt[a + lo : a + hi] = proj["up"](h).view(hi - lo, 3, -1)
                residuals[a + lo : a + hi] = proj["skip"](h).view(hi - lo, 3, -1)
            del h
        left, right = (torch.as_tensor(v, device=jet.device) for v in p.pairs(k, i))
        _products(acc, left, right, P, Q, rows)
        del P, Q, geo, left, right
        if k > 1:
            del route
    return nxt, residuals


@torch.no_grad()
def images(jet, p, plans, tile, rows, return_bytes):
    """Private consumer only. A shared release Jet must never be consumed."""
    if not getattr(jet, "one_shot", False):
        raise ValueError("a private one-shot joint tape is required")
    jet.one_shot = False
    acc = Grid(p, jet.device, return_bytes=return_bytes)
    acc.edges(jet)
    prev = skip = None
    for k, op in enumerate(plans, 1):
        prev, skip = _layer(jet, p, k, op, prev, skip, acc, tile, rows)
        jet.layers[k - 1] = None
    return acc.finish()
