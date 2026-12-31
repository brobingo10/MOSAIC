"""Two-interaction density MACE. Cache first jets and complete per-root answers.

Reuse the 03 bond calculus and the untouched v0.6.1 OMAT kernels. Separate
copies of a hidden input carry the adjoints of each consumer occurrence.
No aggregate reverse variable survives this function.
"""

from __future__ import annotations

from collections import defaultdict
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from mosaic import _omat
from mosaic._images import ImageAccumulator
from mosaic._tace.lifted import add_triangular

from .hidden import attrs, compose, first_pass, interface, local_derivatives
from .jets import First, incidence, payload
from .terms import Term


class _Local:
    """Apply the stock block scatter to just one root in lifted coordinates."""

    add = ImageAccumulator.add

    def __init__(self, like, size):
        self.grid = like.new_zeros((size * size, 9))


def jet_bytes(net, degree):
    # The cached state concatenates the first product and a scalar pair term.
    return payload(degree, net.model.products[0].linear.irreps_out.dim + 1)


@torch.enable_grad()
def _first(frame, uids):
    """Batch only equal degrees. The compressed center order follows uids."""
    net, p = frame.model, frame.plan
    degree = len(frame.incoming[uids[0]])
    if not degree or any(len(frame.edges[x]) != degree for x in uids):
        raise ValueError("incompatible first-jet batch")
    ids = np.concatenate([frame.edges[u] for u in uids])
    src = torch.as_tensor(p.src[ids], dtype=torch.long)
    dst = torch.as_tensor(p.dst[ids], dtype=torch.long)
    r = torch.as_tensor(frame.vectors[ids])
    # On a cold CPU model the profiling executor can emit aten::detach
    # inside a batched higher derivative. Select the graph before the
    # forward pass. No stock warm-up and no retry on a failed derivative.
    with torch.jit.optimized_execution(False):
        lr, h, attr = first_pass(net, torch.as_tensor(frame.types), r, src, dst, frame.rows(uids))
        value = torch.cat((h.detach(), lr.pair.detach()[:, None]), dim=1)
        rows = local_derivatives(lr)
    result = {}
    for i, u in enumerate(uids):
        J, H = compose(lr, attr, rows, degree, i)
        item = First.make(frame.incoming[u], value[i], J, H)
        if item.bytes != jet_bytes(net, degree):
            raise ValueError("unrecognized OMAT dimensions")
        result[u] = item
    return result


def first_jets(frame, uids):
    groups = defaultdict(list)
    for uid in sorted(uids):
        groups[len(frame.edges[uid])].append(uid)
    result = {}
    for degree, group in groups.items():
        # Bound both edge and full-channel curvature temporaries.
        step = max(1, min(16, 64 // degree))
        for i in range(0, len(group), step):
            result.update(_first(frame, group[i : i + step]))
    return result


@torch.enable_grad()
def _last(frame, roots, fields):
    """Differentiate every last-layer occurrence w.r.t. its *own* h, pair."""
    net, p = frame.model, frame.plan
    model, n = net.model, len(roots)
    ids = np.concatenate([frame.edges[u] for u in roots])
    sender = p.src[ids]
    occurrences = [*roots, *(frame.ids[j] for j in sender)]
    w = torch.stack([fields[u].value for u in occurrences]).requires_grad_()
    attr = attrs(net, torch.as_tensor(frame.types[frame.rows(occurrences)]))
    src = torch.arange(n, n + len(ids))
    counts = [len(frame.edges[u]) for u in roots]
    dst = torch.repeat_interleave(torch.arange(n), torch.tensor(counts))
    h0 = w[:, :-1]
    obj = interface(model, attr, h0, n, src, dst, head=net.head_index)
    r = torch.as_tensor(frame.vectors[ids])
    last, h, readout = _omat.forward(obj, 1, h0[:n], r)
    last.layer = model.interactions[1]
    if not last.residual or last.gate_input is not None or last.pair is not None:
        raise ValueError("incompatible last-layer operator")
    first_readout = model.readouts[0](h0[:n], obj.heads)[:, net.head_index]
    offsets = model.atomic_energies_fn(attr[:n])[:, net.head_index]
    energy = offsets + model.scale_shift(w[:n, -1] + first_readout + readout, obj.heads)
    variables = (w, last.r, last.total, last.d, last.z, last.core)
    adj = dict(
        zip(variables, torch.autograd.grad(energy.sum(), variables, retain_graph=True), strict=True)
    )
    seeds, dr = adj[w], adj[last.r]
    _omat.edge_partials(last, adj, dst, False)
    h = h.detach().requires_grad_()
    out = model.scale_shift(model.readouts[-1](h, obj.heads)[:, net.head_index], obj.heads)
    (dh,) = torch.autograd.grad(out.sum(), h, create_graph=True)
    readout_hessian = _omat.grouped_grad(dh, (h,))[0]
    _omat.check(readout_hessian, readout_hessian.transpose(-1, -2))
    return SimpleNamespace(
        layers=(None, last),
        attrs=attr[:n],
        readout=readout_hessian,
        energy=energy.detach(),
        seeds=seeds,
        dr=dr,
        src=sender,
        counts=counts,
    )


def _coordinates(frame, uid):
    """Local derivative slots and maps for each private copy of an input jet."""
    local = ((uid, 0, 0, 0), *frame.incoming[uid])
    mapping = {v: j for j, v in enumerate(local)}
    maps = []
    for j, a, b, c in local:
        columns = [mapping[j, a, b, c]]
        for v, x, y, z in frame.incoming[j]:
            columns.append(mapping.setdefault((v, x + a, y + b, z + c), len(mapping)))
        maps.append(np.array(columns, np.int64))
    slots = np.array(list(mapping), np.int64)
    # Keep an independent check against the release's labelled support.
    if set(mapping) != set(map(tuple, frame.slots(uid).tolist())):
        raise ArithmeticError("missing or duplicated lifted path")
    return slots, maps


@torch.no_grad()
def _terms(frame, roots, fields, coordinates, jet):
    last = jet.layers[1]
    n = len(roots)
    prev, skip = {}, {}
    used = frame.predecessors(roots)
    for uid in used:
        item = fields[uid]
        if item.slots != frame.incoming[uid]:
            raise ArithmeticError("cached bond orientation changed")
        T = incidence(len(item.slots))
        tangent = T.T @ item.grad[:, :-1]
        prev[frame.index[uid]] = last.layer.linear_up(tangent)
        if uid in coordinates:
            skip[uid] = tangent

    results = {}
    offset = 0
    for j, uid in enumerate(roots):
        slots, maps = coordinates[uid]
        size, d = len(slots), jet.counts[j]
        edges = np.arange(offset, offset + d)
        where = slice(offset, offset + d)
        col = torch.arange(1, d + 1)
        # This is one root's private Cartesian Hessian, not a cell-wide grid.
        acc = _Local(jet.dr, size)
        right = torch.arange(size)
        left = right * size
        force = jet.dr.new_zeros((size, 3))

        # Direct bond terms of the second layer.
        force[0] += jet.dr[where].sum(0)
        force[col] -= jet.dr[where]
        K = last.K[where].reshape(d, 9)
        acc.grid[0] += K.sum(0)
        acc.grid[left[col] + col] += K
        acc.grid[left[col]] -= K
        acc.grid[col] -= K

        # Full first-order maps, including the same physical input through
        # several paths, followed by mixed geometry and site curvature.
        msg = jet.dr.new_zeros((size, 3, last.J.size(-1)))
        rho = jet.dr.new_zeros((size, 3, 1))
        msg[col], rho[col] = last.J[where], last.D[where]
        msg[0], rho[0] = -msg[col].sum(0), -rho[col].sum(0)
        _omat.transport(last, jet, edges, maps[1:], prev, acc, left, right, col, msg, 128, False)
        residual = _omat.element(last, skip[uid], jet.attrs[j])
        _, a, b = _omat.site(
            jet, last, j, msg.flatten(0, 1), rho.flatten(0, 1), residual, prev[frame.index[uid]]
        )
        add_triangular(acc, left, right, a, b, frame.model.tile, 1)

        # Intrinsic first-layer curvature. A center and its periodic copies
        # generally have different objective weights within a given root.
        for at, seed in zip(maps, [j, *(n + edges)], strict=True):
            item = fields[int(slots[at[0], 0])]
            T = incidence(len(item.slots))
            weight = jet.seeds[seed]
            gradient = item.grad @ weight
            H = item.curvature(weight)
            inds = torch.as_tensor(at)
            force[inds] -= (T.T @ gradient).view(-1, 3)
            acc.add(left[inds], right[inds], T.T @ H @ T)

        Q = acc.grid.view(size, size, 3, 3)
        # OMAT's mixed term is doubled in one orientation. Polarize its
        # quadratic form here, before any signed shift is identified.
        H = 0.5 * (Q + Q.permute(1, 0, 3, 2))
        results[uid] = Term(slots, float(jet.energy[j]), force.numpy(), H.numpy())
        offset += d
    if offset != len(jet.dr):
        raise ArithmeticError("wrong edge partition")
    return results


def calculate(frame, roots, bank):
    """Compute only missing roots and their missing first-layer derivatives.

    The caller owns bank, a new dictionary with proven-valid jets only.
    """
    roots = sorted(roots)
    used = frame.predecessors(roots)
    missing = used - bank.keys()
    start = perf_counter()
    bank.update(first_jets(frame, missing))
    t0 = perf_counter()
    last_s = 0.0
    terms = {}
    for idx in range(0, len(roots), 32):
        group = roots[idx : idx + 32]
        coords = {uid: _coordinates(frame, uid) for uid in group}
        t1 = perf_counter()
        jet = _last(frame, group, bank)
        last_s += perf_counter() - t1
        terms.update(_terms(frame, group, bank, coords, jet))
        del jet
    return terms, {
        "roots": len(roots),
        "first_new": len(missing),
        "first_reused": len(used) - len(missing),
        "first_s": t0 - start,
        "last_s": last_s,
        "pull_s": perf_counter() - t0 - last_s,
    }
