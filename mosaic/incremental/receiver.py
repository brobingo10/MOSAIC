"""Transfer the root partition to the release's additive receiver programs.

Root-local displacement variables are private between energy roots. No
adjoint of a terminal site is shared with another terminal site or geometry.
"""

from __future__ import annotations

from contextlib import nullcontext
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from mosaic._derivatives import batched_rows

from .terms import Term


def _lift(frame, roots):
    """Translate only the requested root neighborhoods.

    Use (root, atom id, signed shift) as the equivalence class of paths.
    Breadth-first order makes each receiving set a prefix of its inputs.
    """
    keys = [(k, u, 0, 0, 0) for k, u in enumerate(roots)]
    index = {v: i for i, v in enumerate(keys)}
    counts, stops = [len(roots)], [0]
    target, source, edges = [], [], []
    start = 0
    for _ in range(frame.depth):
        stop = len(keys)
        for center in range(start, stop):
            root, uid, x, y, z = keys[center]
            for e, (v, a, b, c) in zip(frame.edges[uid], frame.incoming[uid], strict=True):
                key = (root, v, x + a, y + b, z + c)
                if key not in index:
                    index[key] = len(keys)
                    keys.append(key)
                source.append(index[key])
                target.append(center)
                edges.append(e)
        start = stop
        counts.append(len(keys))
        stops.append(len(edges))
    slots = [[] for _ in roots]
    locations = []
    for which, u, a, b, c in keys:
        locations.append((which, len(slots[which])))
        slots[which].append((u, a, b, c))
    for uid, row in zip(roots, slots, strict=True):
        if set(row) != set(map(tuple, frame.slots(uid).tolist())):
            raise ArithmeticError("incomplete lifted root")
    basis = frame.rows(u for _, u, *_ in keys)
    dev = frame.model.device
    return SimpleNamespace(
        counts=counts,
        stops=stops,
        roots=len(roots),
        link=torch.tensor([target, source], dtype=torch.long, device=dev),
        vectors=torch.as_tensor(frame.vectors[edges], device=dev),
        types=torch.as_tensor(frame.types[basis], device=dev),
        locations=torch.tensor(locations, dtype=torch.long, device=dev).T,
        slots=slots,
    )


@torch.enable_grad()
def _derive(frame, roots, graph):
    width = max(map(len, graph.slots))
    n = len(roots)
    u = graph.vectors.new_zeros((n, width, 3), requires_grad=True)
    delta = u[tuple(graph.locations)]
    r = graph.vectors + delta[graph.link[1]] - delta[graph.link[0]]
    y = frame.model._site_energies(graph.types, graph.link, r, graph)
    if (
        y.shape != (n,)
        or y.dtype != torch.float64
        or not torch.isfinite(y).all()
        or not y.requires_grad
    ):
        raise ValueError("expected differentiable FP64 terminal site energies")
    (gradient,) = torch.autograd.grad(y.sum(), u, create_graph=True)
    # No inter-root paths. The same coordinate seed extracts one row in
    # each unpadded energy root independently, including all polarizations.
    g = (gradient + 0 * u).sum(0).flatten()
    slab = 3 * min(6, frame.model.tile)
    rows = []
    if g.is_cuda and frame.model.name == "mace":
        # A scripted CUDA angular backward can require concrete storage,
        # as in v0.6.1 _derivatives.partials. Do not retry a failed vmap.
        for i in range(len(g)):
            (block,) = torch.autograd.grad(g[i], (u,), retain_graph=i + 1 < len(g))
            rows.append(block[None])
    else:
        for lo in range(0, len(g), slab):
            (block,) = batched_rows(g, (u,), lo, min(lo + slab, len(g)))
            rows.append(block)
    mat = torch.cat(rows).reshape(width, 3, n, width, 3).permute(2, 0, 3, 1, 4)
    forces = -gradient.detach().cpu()
    y = y.detach().cpu()
    mat = mat.cpu()
    result = {}
    for i, (uid, labels) in enumerate(zip(roots, graph.slots, strict=True)):
        m = len(labels)
        result[uid] = Term(
            np.asarray(labels, np.int64),
            float(y[i].detach()),
            forces[i, :m].numpy().copy(),
            mat[i, :m, :m].numpy().copy(),
        )
    return result


def calculate(frame, roots, bank):
    """Retain entire unaffected energy derivatives for general receiver layers."""
    if bank:
        raise ArithmeticError("unexpected hidden cache for receiver program")
    start = perf_counter()
    result = {}
    edges = slots = groups = 0
    planning_s = 0.0
    width = max(frame.plan.counts[-1])
    cuda = frame.model.device.type == "cuda"
    count = 1024 if cuda else 512
    group_size = max(1, min(16, count // (width * max(1, frame.plan.degree))))
    roots = sorted(roots)
    for i in range(0, len(roots), group_size):
        group = roots[i : i + group_size]
        t = perf_counter()
        graph = _lift(frame, group)
        planning_s += perf_counter() - t
        with torch.jit.optimized_execution(False) if cuda else nullcontext():
            result.update(_derive(frame, group, graph))
        slots += graph.counts[-1]
        edges += len(graph.vectors)
        groups += 1
    return result, {
        "roots": len(roots),
        "groups": groups,
        "input_slots": slots,
        "edges": edges,
        "plan_s": planning_s,
        "total_s": perf_counter() - start,
    }
