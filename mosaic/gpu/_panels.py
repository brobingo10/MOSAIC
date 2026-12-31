"""Site-batched density contractions with actual per-site image links."""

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


@torch.no_grad()
def images(jet, p, op, return_bytes, types, batch):
    """Batch equal-width padded panels. All contractions remain site diagonal."""
    acc = Grid(p, jet.device, return_bytes=return_bytes)
    acc.edges(jet)
    width = max(p.counts[1])
    prev = jet.r.new_empty(p.n * width, 3, op.fin)
    skip = None
    for k, lr in enumerate(jet.layers, 1):
        pos = Images(p, k, jet.device, padded=True)
        msg = lr.J.new_zeros(pos.count, 3, lr.J.size(-1))
        rho = lr.D.new_zeros(pos.count, 3, 1)
        for x, y in ((msg, lr.J), (rho, lr.D)):
            x.index_add_(0, pos.direct, y)
            x.index_add_(0, pos.center, y, alpha=-1)
        del x, y, lr.J, lr.D
        if k == 2:
            pos.add_mixed(acc.grid, lr.B.contiguous(), prev)
            del lr.B
            op.bind(lr.angular, lr.weights).add(prev, pos.links, msg)
            del prev
        else:
            nxt = jet.layers[1]
        del lr.angular, lr.weights
        msg = msg.view(p.n, 3 * pos.width, -1)
        rho = rho.view(p.n, 3 * pos.width, 1)
        left, right = pos.pairs.view(2, p.n, pos.width)
        for lo in range(0, p.n, batch):
            hi = min(lo + batch, p.n)
            sites = slice(lo, hi)
            h, a, b = factors(jet, lr, sites, types[sites], msg[sites], rho[sites], skip)
            if k == 1:
                prev[lo * width : hi * width] = nxt.layer.linear_up(h.flatten(0, 1)).view(
                    -1, 3, op.fin
                )
                if nxt.product.use_sc:
                    z = elemental(nxt.skip, h, types[sites])
                    if skip is None:
                        skip = z.new_empty(p.n, *z.shape[1:])
                    skip[sites] = z
                    del z
            acc.add(left[sites], right[sites], torch.bmm(a, b.mT))
            del h, a, b
        jet.layers[k - 1] = None
        del lr, pos, msg, rho, left, right
    return acc.finish()
