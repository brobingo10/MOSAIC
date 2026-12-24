"""Project independent receivers together without merging any image coordinates."""

import numpy as np
import torch

from ._images import ImageAccumulator
from .ifc import IFCs


def _check(y, n):
    if y.dtype != torch.float64 or len(y) != n or not y.numel() or not torch.isfinite(y).all():
        raise ValueError("each step must give finite FP64 features for every receiver")
    return y.reshape(n, -1)


def _project(plan, k, group, state, vectors, previous):
    """Each center and each incoming edge has its own private feature slot."""
    device = state.device
    width = max(plan.counts[k][i] for i in group)
    u = state.new_zeros((len(group), width, 3), requires_grad=True)
    sources = np.concatenate([plan.edges[i] for i in group])
    senders = plan.src[sources]
    ids = torch.as_tensor(np.r_[list(group), senders], dtype=torch.long, device=device)
    targets = np.repeat(np.arange(len(group)), [len(plan.edges[i]) for i in group])
    edge = torch.stack(
        (
            torch.as_tensor(targets, device=device),
            torch.arange(len(group), len(ids), device=device),
        )
    )
    addresses = []
    if previous is not None:
        width_in = previous.shape[1] // 3
        lookup = np.zeros((len(ids), width_in), dtype=np.int64)
        for j, i in enumerate(group):
            size = plan.counts[k - 1][i]
            lookup[j, :size] = np.arange(size) + j * width
    offset = 0
    for base, i in enumerate(group):
        cols, mapped = plan.gather(k, i)
        addresses.append(cols + base * width)
        if previous is not None:
            # Slots for the previous image Jacobians are shared by primal
            # species only. Each view receives its own image displacements.
            for j, pos in enumerate(mapped, len(group) + offset):
                lookup[j, : len(pos)] = pos + base * width
        offset += len(cols)
    direct = torch.as_tensor(np.concatenate(addresses), device=device)
    bonds = (
        vectors[torch.as_tensor(sources, device=device)] + u.flatten(0, 1)[direct] - u[edge[0], 0]
    )
    h = state[ids]
    if previous is not None:
        inputs = u.flatten(0, 1)[torch.as_tensor(lookup, device=device)]
        h = h + torch.bmm(inputs.reshape(len(ids), 1, -1), previous[ids]).squeeze(1)
    return u, ids, edge, h, bonds


def _contract(y, u, adjoint, propagate, batch):
    """One seed per local coordinate, simultaneously in all receivers.

    There is no path from y[i] to u[j] or a[j] for j != i. Thus summing
    g over receivers before taking its VJPs loses no cross term.
    """
    a = adjoint.detach().requires_grad_(propagate)
    anchor = (u.square().sum() + u.sum() * a.sum()) * 0
    (g,) = torch.autograd.grad((y * a).sum() + anchor, u, create_graph=True)
    g = g.sum(0).flatten()
    inputs = (u, a) if propagate else (u,)
    step = 3 if batch is None else 3 * batch
    for lo in range(0, len(g), step):
        hi = min(lo + step, len(g))
        if batch is None:
            result = [
                torch.autograd.grad(g[row], inputs, retain_graph=row + 1 < len(g))
                for row in range(lo, hi)
            ]
            yield lo, hi, tuple(torch.stack(p) for p in zip(*result, strict=True))
        else:
            seeds = u.new_zeros((hi - lo, len(g)))
            seeds.diagonal(offset=lo).fill_(1)

            retain = hi < len(g)

            def vjp(seed, more=retain):
                return torch.autograd.grad(g, inputs, grad_outputs=seed, retain_graph=more)

            yield lo, hi, torch.vmap(vjp)(seeds)


def primal(crystal, plan, embedding, update):
    dev = embedding.device
    src, dst = (torch.as_tensor(x, dtype=torch.long, device=dev) for x in (plan.src, plan.dst))
    edges = torch.stack((dst, src))
    x = torch.tensor(crystal.positions, device=dev, requires_grad=True)
    vectors = x[src] - x[dst] - torch.as_tensor(plan.S @ crystal.cell, device=dev)
    states = [_check(embedding.detach(), plan.n).requires_grad_()]
    for k in range(1, plan.depth + 1):
        y = update(k, slice(None), states[-1], vectors, edges, plan.n)
        states.append(_check(y, plan.n))
    if states[-1].shape != (plan.n, 1):
        raise ValueError("last step must give one energy per site")
    energy = states[-1].sum()
    if not all(s.requires_grad for s in states[1:]):
        raise ValueError("a hidden layer is disconnected from the energy")
    force, *adjoints = torch.autograd.grad(energy, (x, *states[1:]), allow_unused=True)
    if force is None or any(a is None for a in adjoints):
        raise ValueError("energy disconnected from positions or a hidden layer")
    vectors = vectors.detach()
    return [s.detach() for s in states], adjoints, energy.item(), -force.cpu().numpy(), vectors


@torch.enable_grad()
def grouped_response(crystal, plan, embedding, update, metadata, *, tile, row_batch, group_size):
    """Differentiate all one-hop receiver functions with shared row seeds."""
    dev = embedding.device
    states, adjoints, energy, forces, vectors = primal(crystal, plan, embedding, update)
    acc = ImageAccumulator(plan, dev)
    previous = None
    for k, adjoint in enumerate(adjoints, 1):
        state = states[k - 1].detach()
        next_layer = None
        if k < plan.depth:
            next_layer = state.new_zeros(plan.n, 3 * max(plan.counts[k]), adjoint.size(1))
        for start in range(0, plan.n, group_size):
            group = range(start, min(start + group_size, plan.n))
            u, ids, edge, h, bond = _project(plan, k, group, state, vectors, previous)
            y = _check(update(k, ids, h, bond, edge, len(group)), len(group))
            pairs = [tuple(torch.as_tensor(x, device=dev) for x in plan.pairs(k, i)) for i in group]
            adj = adjoint[group.start : group.stop]
            batch = min(tile, row_batch) if row_batch is not None else None
            result = _contract(y, u, adj, next_layer is not None, batch)
            for lo, hi, derivatives in result:
                if next_layer is not None:
                    next_layer[group.start : group.stop, lo:hi] = derivatives[1].transpose(0, 1)
                for j, (left, right) in enumerate(pairs):
                    end = min(hi, len(left) * 3)
                    if end > lo:
                        acc.add(
                            left[lo // 3 : end // 3],
                            right,
                            derivatives[0][: end - lo, j, : len(right)],
                        )
        previous = next_layer
    r, b = acc.finish()
    meta = dict(
        metadata,
        energy_eV=energy,
        dtype="float64",
        plan=plan.cost(),
        derivative="independent receiver groups with shared Cartesian seeds",
    )
    if row_batch is not None:
        meta.update(row_batch=row_batch, row_engine="vmap")
    return IFCs(crystal, r, b, meta, forces)
