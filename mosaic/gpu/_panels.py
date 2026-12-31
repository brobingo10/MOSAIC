"""Site-batched density contractions with actual per-site image links."""

import numpy as np
import torch

from ._images import Grid, Images


def elemental(skip, x, kinds):
    """Each row block shares one learned elemental matrix per path."""
    count, rows, _ = x.shape
    out = [None] * len(skip.widths)
    for sl, width, oi, w, scale in skip.paths:
        t = x[:, :, sl].reshape(count, rows, width, -1).transpose(2, 3)
        product = torch.bmm(t.reshape(count, -1, width), w[kinds] * scale)
        y = product.view(count * rows, -1, w.size(-1)).transpose(1, 2).flatten(1)
        out[oi] = y if out[oi] is None else out[oi] + y
    return skip._combine(x.flatten(0, 1), out).view(count, rows, -1)


def factors(jet, lr, sites, kinds, msg, rho, skip):
    count, rows, _ = msg.shape
    norm = lr.d[sites, None, :]
    delta = lr.layer.linear(msg.flatten(0, 1)).view(count, rows, -1)
    dz = (delta - rho * lr.z[sites, None, :]) / norm
    radial = -2 * torch.bmm(dz, lr.az[sites, :, None])
    feat = dz if lr.residual else elemental(lr.skip, dz, kinds)
    f = lr.layer.reshape(feat.flatten(0, 1)).view(count, rows, lr.channels, lr.width)
    ops = torch.cat([lr.hess[sites], *(j[sites].mT for j in lr.jac)], dim=-1)
    all_parts = (f.transpose(1, 2) @ ops).transpose(1, 2)
    sizes = [lr.width, *(j.size(2) for j in lr.jac)]
    hv, *parts = all_parts.split(sizes, dim=-1)
    h = lr.product.linear(torch.cat([x.flatten(2) for x in parts], 2).flatten(0, 1))
    h = h.view(count, rows, -1)
    a, b = [rho / norm, f.flatten(2)], [radial, hv.flatten(2)]
    if lr.k:
        if skip is not None:
            # Previous images are a prefix. All inactive rows are exact zeros.
            h[:, : skip.size(1)] += skip[sites]
        a.append(h)
        b.append(torch.bmm(h, jet.readout[sites]))
    return h, torch.cat(a, 2), torch.cat(b, 2)


def _messages(lr, pos, edges, lo, hi, bound, prev):
    """Only one site packet of raw J/D. CSR addresses stay global."""
    first = lo * pos.width
    count = (hi - lo) * pos.width
    msg = lr.J.new_zeros(count, 3, lr.J.size(-1))
    rho = lr.D.new_zeros(count, 3, 1)
    if edges is None:
        direct, center = pos.direct, pos.center
    else:
        direct, center = pos.direct[edges] - first, pos.center[edges] - first
    for x, y in ((msg, lr.J), (rho, lr.D)):
        values = y if edges is None else y[edges]
        x.index_add_(0, direct, values)
        x.index_add_(0, center, values, alpha=-1)
    if bound is not None:
        bound.add(prev, pos.links, msg, first=first)
    return msg.view(hi - lo, 3 * pos.width, -1), rho.view(hi - lo, 3 * pos.width, 1)


@torch.no_grad()
def images(jet, p, op, return_bytes, types, batch, packet, tile, receiver):
    """Stream receiver packets, with separate site and Cartesian Gram tiles."""
    acc = Grid(p, jet.device, return_bytes=return_bytes)
    acc.edges(jet)
    width = max(p.counts[1])
    prev = jet.r.new_empty(p.n * width, 3, op.fin)
    skip = None
    if packet < p.n:
        # Bijective partition by receiver, independent of input edge order.
        ordered = torch.as_tensor(np.concatenate(p.edges), device=jet.device)
        cuts = np.cumsum([0, *map(len, p.edges)])
    positions = receiver(p, jet.device) if receiver is not None else None
    for k, lr in enumerate(jet.layers, 1):
        pos = positions[k - 1] if positions else Images(p, k, jet.device, padded=True)
        bound = None
        if k == 2:
            # This mixed term uses the physical CSR exactly once, including
            # senders that are outside the receiving packet.
            pos.add_mixed(acc.grid, lr.B.contiguous(), prev)
            del lr.B
            bound = op.bind(lr.angular, lr.weights)
        else:
            nxt = jet.layers[1]
        del lr.angular, lr.weights
        left, right = pos.pairs.view(2, p.n, pos.width)
        for start in range(0, p.n, packet):
            end = min(start + packet, p.n)
            edges = ordered[cuts[start] : cuts[end]] if packet < p.n else None
            msg, rho = _messages(lr, pos, edges, start, end, bound, prev)
            if end == p.n:
                del lr.J, lr.D
                if k == 2:
                    del prev, bound
            for lo in range(start, end, batch):
                hi = min(lo + batch, end)
                sites = slice(lo, hi)
                local = slice(lo - start, hi - start)
                h, a, b = factors(jet, lr, sites, types[sites], msg[local], rho[local], skip)
                if k == 1:
                    prev[lo * width : hi * width] = nxt.layer.linear_up(h.flatten(0, 1)).view(
                        -1, 3, op.fin
                    )
                    if nxt.residual and nxt.product.use_sc:
                        z = elemental(nxt.skip, h, types[sites])
                        if skip is None:
                            skip = z.new_empty(p.n, *z.shape[1:])
                        skip[sites] = z
                        del z
                for r in range(0, pos.width, tile):
                    stop = min(pos.width, r + tile)
                    gram = torch.bmm(a[:, 3 * r : 3 * stop], b.mT)
                    acc.add(left[sites, r:stop], right[sites], gram)
                    del gram
                del h, a, b
            del msg, rho
        jet.layers[k - 1] = None
        del lr, pos, left, right
    return acc.finish()
