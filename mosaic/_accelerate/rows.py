"""Full Cartesian force rows recovered from representative directional VJPs.

Use only the scalar energy interface, independent of the hidden irreps.
"""

import numpy as np
import torch

from mosaic._derivatives import batched_rows
from mosaic._images import ImageAccumulator


def _scatter(acc, i, atoms, shifts, block):
    p = acc.plan
    if np.any(np.abs(shifts) > p.ranges):
        raise ArithmeticError("row reached outside planned support")
    idx = (i * p.size + p.size // 2 + shifts @ p.out_mult) * p.n + atoms
    acc.grid.numpy()[idx] = block.reshape(-1, 9)


def reconstruct(acc, g, graph, values, frames):
    """Each operation has its own right-hand permutation and polar action."""
    start = 0
    for i, f in zip(g.rep, frames, strict=True):
        measured = values[start : start + len(f.seeds)]
        start += len(f.seeds)
        # The graph is a union over origins. Some vertices are out of this row's support.
        # Test exact zeros, never use a magnitude threshold.
        active = np.flatnonzero(np.any(measured, axis=(0, 2)))
        if not len(active):
            continue
        j, r = graph.atoms[active], graph.shifts[active]
        # Each lane can address a different physical image. Map to a common
        # frame before inverting the 3x3 matrix, never afterwards.
        lanes = []
        for h, k in zip(f.op, f.lane, strict=True):
            b, t = g.apply(h, i, j, r)
            if np.any(abs(t) > acc.plan.ranges):
                raise ArithmeticError("invalid stabilizer action")
            address = (t @ acc.plan.out_mult) * acc.plan.n + b
            lanes.append((address, measured[k, active] @ g.Q[h].T))
        keys, where = np.unique(np.stack([t[0] for t in lanes]), return_inverse=True)
        where = where.reshape(3, -1)
        buf = np.zeros((len(keys), 3, 3))
        for k, (_, w) in enumerate(lanes):
            buf[where[k], k] = w
        base = f.inverse @ buf
        j = keys % acc.plan.n
        r = (keys // acc.plan.n + acc.plan.size // 2)[
            :, None
        ] // acc.plan.out_mult % acc.plan.out_dims - acc.plan.ranges
        for target in np.unique(g.pi[:, i]):
            h = g.transport[target]
            idx, t = g.apply(h, i, j, r)
            q = g.Q[h]
            _scatter(acc, target, idx, t, q @ base @ q.T)
    if start != len(values):
        raise ArithmeticError("wrong number of Cartesian observations")


@torch.enable_grad()
def graph_rows(net, c, p, types, meta, graph, group, *, batch=1):
    """Same translated graph and primitive force as v0.6.1, fewer second derivatives."""
    basis = torch.as_tensor(graph.atoms, device=types.device)
    links = torch.as_tensor(graph.links, device=types.device)
    bonds = c.positions[p.src] - c.positions[p.dst] - p.S @ c.cell
    u = torch.zeros(len(basis), 3, dtype=torch.float64, device=types.device, requires_grad=True)
    vec = torch.as_tensor(bonds[graph.edges], device=types.device) + u[links[1]] - u[links[0]]
    y = net._site_energies(types[basis], links, vec, graph)
    primitive = net.primitive_energy
    if (
        y.dtype != u.dtype
        or not torch.isfinite(y).all()
        or y.shape != (() if primitive else (graph.roots,))
    ):
        raise ValueError("invalid translated energy")
    if primitive:
        with torch.no_grad():
            e = primitive(types, p, torch.as_tensor(bonds, device=types.device))
            if e.ndim or e.dtype != u.dtype or not torch.isfinite(e):
                raise ValueError("invalid primitive energy")
            energy = e.item()
    else:
        energy = y[: p.n].sum().item()
    (gradient,) = torch.autograd.grad(y.sum(), u, create_graph=True)
    grad = gradient[: p.n] + 0 * u[: p.n]
    frames = [group.frame(group.stabilizer[i]) for i in group.rep]
    projected = torch.cat(
        [
            torch.as_tensor(f.seeds, device=types.device) @ grad[i]
            for i, f in zip(group.rep, frames, strict=True)
        ]
    )
    rows = []
    for lo in range(0, len(projected), batch):
        stop = min(lo + batch, len(projected))
        if stop == lo + 1:
            rows.append(
                torch.autograd.grad(projected[lo], u, retain_graph=stop < len(projected))[0][None]
            )
        else:
            rows.append(batched_rows(projected, (u,), lo, stop)[0])
    # Only measured Cartesian rows and forces cross to the host.
    acc = ImageAccumulator(p, torch.device("cpu"))
    reconstruct(acc, group, graph, torch.cat(rows).cpu().numpy(), frames)
    return acc.result(
        c,
        meta,
        energy,
        -grad.detach().cpu().numpy(),
        derivative="transported Cartesian rows",
        probes=len(projected),
        full_rows=3 * p.n,
        probe_batch=batch,
        frame_conditions=[float(np.linalg.cond(f.inverse)) for f in frames],
        **graph.cost(),
    )
