"""Derivative of all translates of a subset of readout sites.

Single process. CPU FP64 density MACE. Only the output sites are selected,
never the incoming displacements.
"""

from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import one_hot

from mosaic import _omat, _trained
from mosaic._images import ImageAccumulator
from mosaic._tace.lifted import add_triangular

from .interval import Plan


class Accumulator:
    add = ImageAccumulator.add

    def __init__(self, p, device):
        self.plan = p
        self.device = device
        self.grid = torch.zeros((p.layout.length, 9), dtype=torch.float64, device=device)

    def edges(self, jet):
        for ids, scale in zip(self.plan.edge_ids, (1.0, 1.0, -1.0, -1.0), strict=True):
            k = torch.as_tensor(ids, device=self.device)
            self.grid.index_add_(0, k, jet.K.flatten(1), alpha=scale)

    def finish(self, *, quadratic):
        return self.plan.layout.gather(self.grid.cpu().numpy(), quadratic=quadratic)


def backward(p, roots, code=None):
    """Roots, then their other senders, then the remaining two-hop senders."""
    keep = sorted(set(roots))
    if not keep or min(keep) < 0 or max(keep) >= p.n:
        raise ValueError("invalid roots")
    stops = [len(keep)]
    for _ in range(p.depth):
        extra = {v for i in keep for v, *_ in p.walk.down[i]} - set(keep)
        keep.extend(sorted(extra))
        stops.append(len(keep))
    at = {v: i for i, v in enumerate(keep)}
    ids = np.concatenate([p.edges[v] for v in keep[: stops[1]]])
    sources, targets = (np.array([at[u] for u in x[ids]], np.int64) for x in (p.src, p.dst))
    length = int(np.sum(targets < stops[0]))
    if (
        np.any(targets[length:] < stops[0])
        or np.any(targets[:length] >= stops[0])
        or np.any(sources[:length] >= stops[1])
    ):
        raise ArithmeticError("invalid incoming prefix")
    if code is not None:
        m, d, h = code
        code = m, d, h[keep]
    plan = Plan(len(keep), sources, targets, p.S[ids], p.depth, code, allow_empty_receivers=True)
    plan.stops = stops
    plan.ne = [len(ids), length]
    plan.global_index = np.asarray(keep, np.int64)
    return plan


class ResidualSenderLayer:
    """In a residual update the skip branch sees just the receiver prefix."""

    def __init__(self, base, senders):
        self.base, self.senders = base, senders

    def __getattr__(self, name):
        return getattr(self.base, name)

    def linear_up(self, h):
        return self.base.linear_up(self.senders)


class ModelView:
    """Unchanged weights, with incoming-edge attributes from the full sender set."""

    def __init__(self, base, attrs, n, senders):
        self.base, self.all_attrs, self.count = base, attrs, n
        self.interactions = (
            base.interactions[0],
            ResidualSenderLayer(base.interactions[1], senders),
        )

    def __getattr__(self, name):
        return getattr(self.base, name)

    def radial_embedding(self, lengths, attrs, edge, numbers):
        return self.base.radial_embedding(lengths, self.all_attrs, edge, numbers)

    def pair_repulsion_fn(self, lengths, attrs, edge, numbers):
        return self.base.pair_repulsion_fn(lengths, self.all_attrs, edge, numbers)[: self.count]


class RootJet:
    @torch.enable_grad()
    def __init__(self, p, q):
        backend = p.model
        self.device = backend.device
        self.model = model = backend.model
        self.head_index = backend.head_index
        self.attrs = one_hot(p.types[q.global_index], len(backend.species)).double()
        self.src, self.dst = (torch.as_tensor(x) for x in (q.src, q.dst))
        x = torch.tensor(p.crystal.positions[q.global_index])
        self.r = x[self.src] - x[self.dst] - x.new_tensor(q.S) @ x.new_tensor(p.crystal.cell)
        n0, n1, n2 = q.stops
        self.layers, readouts = [], []
        h = model.node_embedding(self.attrs)
        for k, (n, last) in enumerate(zip((n1, n0), q.ne, strict=True)):
            view = ModelView(model, self.attrs[: len(h)], n, h)
            src, dst = self.src[:last], self.dst[:last]
            obj = SimpleNamespace(
                model=view,
                attrs=self.attrs[:n],
                n=n,
                src=src,
                dst=dst,
                edge=torch.stack((src, dst)),
                head_index=self.head_index,
                heads=self.src.new_full((n,), self.head_index),
            )
            lr, h, e = _omat.forward(obj, k, h if not k else h[:n], self.r[:last])
            lr.layer = model.interactions[k]
            if lr.residual != bool(k) or lr.gate_input is not None or (lr.pair is None) != bool(k):
                raise ValueError("unexpected density interactions")
            self.layers.append(lr)
            readouts.append(e[:n0])
        first, second = self.layers
        self.heads = obj.heads
        offsets = model.atomic_energies_fn(self.attrs[:n0])[:, self.head_index]
        total = first.pair[:n0] + readouts[0] + readouts[1]
        values = offsets + model.scale_shift(total, self.heads)
        self.site_energy = values.detach().numpy().copy()
        energy = values.sum()
        self.energy = float(energy.detach())
        variables = [first.r, second.r, first.pair]
        for lr in self.layers:
            variables.extend([lr.total, lr.d, lr.z, lr.core])
        grads = torch.autograd.grad(energy, variables, retain_graph=True)
        adj = dict(zip(variables, grads, strict=True))
        gradient = grads[0].clone()
        gradient[: q.ne[1]] += grads[1]
        self.forces = (
            (_omat.aggregate(gradient, self.dst, n2) - _omat.aggregate(gradient, self.src, n2))
            .detach()
            .numpy()
        )
        for lr, last in zip(self.layers, q.ne, strict=True):
            _omat.edge_partials(lr, adj, self.dst[:last], False)
        self.K = first.K.clone()
        self.K[: q.ne[1]] += second.K
        h = h.detach().requires_grad_()
        e = model.scale_shift(model.readouts[-1](h, self.heads)[:, self.head_index], self.heads)
        (dh,) = torch.autograd.grad(e.sum(), h, create_graph=True)
        self.readout = _omat.grouped_grad(dh, (h,))[0]
        _omat.check(self.readout, self.readout.transpose(-1, -2))


@torch.no_grad()
def assemble(jet, q, tile):
    acc = Accumulator(q, jet.device)
    acc.edges(jet)
    prev, skip, counts = [], [], []
    for k, lr in enumerate(jet.layers, 1):
        total = 0
        for i in range(q.stops[2 - k]):
            s, edges = q.counts[k][i], q.edges[i]
            total += s * s
            columns, mapped = q.gather(k, i)
            col, index = torch.as_tensor(columns), torch.as_tensor(edges)
            msg = jet.r.new_zeros((s, 3, lr.J.size(-1)))
            rho = jet.r.new_zeros((s, 3, 1))
            msg[col], rho[col] = lr.J[index], lr.D[index]
            msg[0], rho[0] = -msg[col].sum(0), -rho[col].sum(0)
            left, right = [torch.as_tensor(x) for x in q.pairs(k, i)]
            if k == 2:
                _omat.transport(lr, q, edges, mapped, prev, acc, left, right, col, msg, 128, False)
            h, a, b = _omat.site(
                jet,
                lr,
                i,
                msg.flatten(0, 1),
                rho.flatten(0, 1),
                skip[i] if k == 2 else None,
                prev[i] if k == 2 else None,
            )
            if k == 1:
                second = jet.layers[1]
                prev.append(second.layer.linear_up(h))
                if i < q.stops[0]:
                    skip.append(_omat.element(second, h, jet.attrs[i]))
            add_triangular(acc, left, right, a, b, tile, 1)
        counts.append(total)
    return acc.finish(quadratic=True), counts


@dataclass
class Partial:
    indices: np.ndarray
    arcs: np.ndarray
    X: np.ndarray
    energy: float
    forces: np.ndarray


def partial(p, roots, code=None):
    start = perf_counter()
    q = backward(p, roots, code)
    t0 = perf_counter()
    with _trained.default_dtype(torch.float64):
        j = RootJet(p, q)
        t1 = perf_counter()
        x, counts = assemble(j, q, p.model.tile)
    m = q.global_index
    rows = q.labels.arcs.copy()
    rows[:, :2] = m[rows[:, :2]]
    result = Partial(m, rows, x, j.energy, j.forces)
    t2 = perf_counter()
    return result, {
        "plan_s": t0 - start,
        "jet_s": t1 - t0,
        "build_s": t2 - t1,
        "elapsed_s": t2 - start,
        "sites": q.stops,
        "edges": q.ne,
        "pairs": counts,
        "slots": q.layout.length,
        "blocks": len(x),
        "nonzero": int(np.sum(np.any(x != 0, axis=(1, 2)))),
    }
