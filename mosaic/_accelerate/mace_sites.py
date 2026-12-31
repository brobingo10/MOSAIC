"""Batched site factors for the two-layer density MACE CPU tape."""

from collections import defaultdict

import numpy as np
import torch

from mosaic import _omat

from . import cpu
from .mace_projection import Projection


class GroupedElement(_omat.ElementLinear):
    """Only put one copy of the elemental map per species on the energy tape."""

    def __call__(self, x, attrs):
        kinds = _omat.species_indices(attrs)
        rows, parts = [], []
        for kind in torch.unique(kinds):
            idx = torch.nonzero(kinds == kind, as_tuple=True)[0]
            rows.append(idx)
            parts.append(_omat.by_kind(self, x.index_select(0, idx), int(kind)))
        return torch.cat(parts).index_select(0, torch.argsort(torch.cat(rows)))


def groups(jet, lr, p, limit):
    """Only the first layer applies a fixed-species map to the whole batch."""
    kinds = _omat.species_indices(jet.attrs).tolist()
    buckets = defaultdict(list)
    for i, count in enumerate(p.counts[lr.k + 1]):
        buckets[int(count), kinds[i] if not lr.k else None].append(i)
    for (count, _), sites in buckets.items():
        for lo in range(0, len(sites), limit):
            yield count, sites[lo : lo + limit]


def project(jet, lr, ids, msg, rho):
    count, rows, _ = msg.shape
    norm = lr.d[ids, None, :]
    z = lr.z[ids, None, :]
    delta = lr.layer.linear(msg.flatten(0, 1)).view(count, rows, -1)
    dz = (delta - rho * z) / norm
    radial = -2 * torch.bmm(dz, lr.az[ids, :, None])
    flat = dz.flatten(0, 1)
    feat = flat if lr.k else _omat.element(lr, flat, jet.attrs[ids[0]])
    f = lr.layer.reshape(feat).view(count, rows, lr.channels, lr.width)
    return f, radial


def factors(jet, lr, ids, msg, rho, skip, *, projection=None):
    """Keep all scalar denominators, Jacobians, Hessians and readouts site-specific."""
    count, rows, _ = msg.shape
    idx = ids
    if projection is None:
        f, radial = project(jet, lr, ids, msg, rho)
    else:
        f, radial = projection(jet, lr, ids, msg, rho)
    if ids[-1] - ids[0] + 1 == count:
        idx = slice(ids[0], ids[0] + count)
    norm = lr.d[idx, None, :]
    # One batch of contractions for the feature curvature and every
    # polynomial output. The contracted index is the magnetic component.
    ops = torch.cat([lr.hess[idx], *(j[idx].mT for j in lr.jac)], dim=-1)
    all_parts = (f.transpose(1, 2) @ ops).transpose(1, 2)
    sizes = [lr.width, *(j.size(2) for j in lr.jac)]
    hv, *parts = all_parts.split(sizes, dim=-1)
    h = lr.product.linear(torch.cat([x.flatten(2) for x in parts], 2).flatten(0, 1))
    h = h.view(count, rows, -1)
    if projection is not None:
        # The first layer has no residual or readout channels in its
        # quadratic factors. Fill the panels without flattening strided hv.
        a = f.new_empty(count, rows, 1 + lr.channels * lr.width)
        b = torch.empty_like(a)
        a[:, :, :1].copy_(rho / norm)
        b[:, :, :1].copy_(radial)
        a[:, :, 1:].view_as(f).copy_(f)
        b[:, :, 1:].view_as(f).copy_(hv)
        return h, a, b
    a, b = [rho / norm, f.flatten(2)], [radial, hv.flatten(2)]
    if lr.k:
        for ix, i in enumerate(ids):
            h[ix, : len(skip[i])] += skip[i]
        a.append(h)
        b.append(torch.bmm(h, jet.readout[ids]))
    return h, torch.cat(a, 2), torch.cat(b, 2)


class Transport:
    """Apply the measured second-layer map to every incoming image link."""

    def __init__(self, lr, previous):
        self.plan, self.kernel = lr.link_map
        self.weights = lr.weights.contiguous()
        rows = torch.cat(previous)
        self.rows = rows.view(-1, 3, rows.size(1))
        x = _omat.channels(rows, lr.layer.conv_tp.irreps_in1, 128)
        self.x = x.transpose(1, 2).contiguous().view(-1, 3, 4, 128)

    def add(self, lr, p, ids, acc, msg, rho):
        slots, links, direct = [], [], []
        size = msg.size(1)
        for j, i in enumerate(ids):
            left, right = p.pairs(2, i)
            slots.append((torch.from_numpy(left), torch.from_numpy(right)))
            col, mapped = p.gather(2, i)
            for e, c, route in zip(p.edges[i], col, mapped, strict=True):
                direct.append((e, j * size + c))
                # The previous state is in physical site/slot order. Each
                # route maps its slots into this receiver's current frame.
                start = p.cuts[1][p.src[e]]
                links.extend(
                    (e, start + k, j * size + t, left[c] + right[t], left[0] + right[t])
                    for k, t in enumerate(route)
                )

        edge, dest = torch.from_numpy(np.asarray(direct, dtype=np.int64)).T
        out = msg.flatten(0, 1)
        out.index_add_(0, dest, lr.J[edge])
        rho.flatten(0, 1).index_add_(0, dest, lr.D[edge])
        msg[:, 0] = -msg[:, 1:].sum(1)
        rho[:, 0] = -rho[:, 1:].sum(1)

        # The mixed derivative contributes to each endpoint with opposite
        # signs. Only the incoming feature terms need sorting by destination.
        index = np.asarray(links, dtype=np.int64)
        edge, source, _, bond, center = torch.from_numpy(index).T
        mixed = torch.bmm(lr.B[edge], self.rows[source].mT).reshape(-1, 9)
        acc.grid.index_add_(0, bond, mixed, alpha=2.0)
        acc.grid.index_add_(0, center, mixed, alpha=-2.0)
        order = np.argsort(index[:, 2], kind="stable")
        cpu.links(
            self.plan, self.x, self.kernel, self.weights, torch.from_numpy(index[order, :3]), out
        )
        return slots


def receivers(jet, lr, p, previous, skip, next_state, next_skip, acc, batch, schedule):
    """Image addresses and mixed terms stay individual, even in a shared contraction."""
    projection = None
    if schedule.scales:
        if lr.k != 0:
            raise ValueError("only the first density map can be composed")
        projection = Projection(lr, schedule.scales)
    transport = Transport(lr, previous) if hasattr(lr, "link_map") else None
    for size, ids in groups(jet, lr, p, schedule.size):
        msg = jet.r.new_zeros((len(ids), size, 3, _omat.message_width(lr)))
        rho = jet.r.new_zeros((len(ids), size, 3, 1))
        if transport is None:
            slots = [
                _omat.incoming(jet, lr, p, i, previous, acc, msg[j], rho[j], batch, False)
                for j, i in enumerate(ids)
            ]
        else:
            slots = transport.add(lr, p, ids, acc, msg, rho)
        h, a, b = factors(
            jet, lr, ids, msg.flatten(1, 2), rho.flatten(1, 2), skip, projection=projection
        )
        if not lr.k:
            nxt = jet.layers[1]
            rows = h.flatten(0, 1)
            up = nxt.layer.linear_up(rows).view(len(ids), 3 * size, -1)
            sc = _omat.element(nxt, rows, jet.attrs[ids[0]]).view(len(ids), 3 * size, -1)
            for j, i in enumerate(ids):
                next_state[i], next_skip[i] = up[j], sc[j]
        for j, (left, right) in enumerate(slots):
            yield left, right, a[j], b[j]
