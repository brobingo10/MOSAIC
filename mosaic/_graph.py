"""Exact Cartesian rows on a finite neighborhood of the primitive basis.

The first n vertices are the displaced atoms. The first roots vertices are
*all* site energies that can see them. The remaining vertices supply their
inputs. No boundary is periodically identified, even for self-images.
"""

import numpy as np
import torch

from ._images import ImageAccumulator
from .ifc import IFCs


class GraphLimit(Exception):
    """An automatic planning limit was exceeded before evaluating the model."""


class Neighborhood:
    """A shared input graph for the translated energies, in breadth-first order.

    For layerwise evaluators, only targets at most depth-k hops from an
    energy root are needed at layer k. Whole-graph models get the induced
    subgraph, including bonds in both directions when the model is symmetric.
    """

    def __init__(self, support, *, induced=False, edge_limit=None):
        self.n = n = support.n
        index = {(i, 0, 0, 0): i for i in range(n)}
        # If (j, R) feeds energy i, energy (i, -R) feeds row (j, 0).
        # Take the union, never a sum over paths or over displaced atoms.
        for i, labels in enumerate(support.orders[-1]):
            for r in -support.decode(labels)[1]:
                index.setdefault((i, *map(int, r)), len(index))
        keys = list(index)
        self.roots = len(index)
        self.counts = [len(keys)]
        self.stops = [0]
        incoming = [
            [(int(e), int(support.src[e]), *map(int, -support.S[e])) for e in group]
            for group in support.edges
        ]
        centers, neighbors, edges = [], [], []
        start = 0
        for level in range(support.depth + int(induced)):
            stop = len(keys)
            for center in range(start, stop):
                i, x, y, z = keys[center]
                for e, j, a, b, c in incoming[i]:
                    label = (j, x + a, y + b, z + c)
                    neighbor = index.get(label)
                    if neighbor is None:
                        if level == support.depth:
                            continue
                        index[label] = neighbor = len(keys)
                        keys.append(label)
                    centers.append(center)
                    neighbors.append(neighbor)
                    edges.append(e)
                if edge_limit is not None and len(edges) > edge_limit:
                    raise GraphLimit
            start = stop
            self.counts.append(len(keys))
            self.stops.append(len(edges))
        labels = np.asarray(keys, dtype=np.int64)
        self.atoms = labels[:, 0]
        self.shifts = labels[:, 1:]
        self.links = np.asarray([centers, neighbors], dtype=np.int64)
        self.edges = np.asarray(edges, dtype=np.int64)
        if np.any(np.abs(self.shifts) > support.ranges):
            raise RuntimeError("translated input outside the image support")

    def cost(self):
        return {
            "graph_nodes": len(self.atoms),
            "graph_edges": len(self.edges),
            "energy_roots": self.roots,
            "central_rows": 3 * self.n,
        }


def _rows(central, u, tile, batch):
    """Yield (first atom, last atom, 3*atoms x nodes x 3), freeing the final tape."""
    if batch is None:
        flat = central.flatten()
        for lo in range(0, len(central), tile):
            hi = min(lo + tile, len(central))
            rows = [
                torch.autograd.grad(flat[k], u, retain_graph=k + 1 < len(flat))[0]
                for k in range(3 * lo, 3 * hi)
            ]
            yield lo, hi, torch.stack(rows)
    else:
        step = min(tile, batch)
        for lo in range(0, len(central), step):
            hi = min(lo + step, len(central))
            unit = u.new_zeros((3 * (hi - lo), central.numel()))
            unit.diagonal(offset=3 * lo).fill_(1)

            retain = hi < len(central)

            def vjp(seed, more=retain):
                return torch.autograd.grad(central, u, grad_outputs=seed, retain_graph=more)[0]

            yield lo, hi, torch.vmap(vjp)(unit.view(-1, *central.shape))


def _independent(graph, copies):
    """Interleave independent copies of each atom, preserving receiver prefixes."""
    from copy import copy

    other = copy(graph)
    other.n *= copies
    other.roots *= copies
    other.counts = [n * copies for n in graph.counts]
    other.stops = [n * copies for n in graph.stops]
    other.atoms = graph.atoms.repeat(copies)
    links = (graph.links[:, :, None] * copies + np.arange(copies)).reshape(2, -1)
    order = links[0].argsort(kind="stable")
    other.links = np.ascontiguousarray(links[:, order])
    other.edges = graph.edges[order // copies]
    return other


def _separate_rows(g, u, n, copies):
    """Each replica supplies a disjoint Cartesian row without a batched tensor."""
    central = g.view(-1, copies, 3)[:n].transpose(1, 2).reshape(-1, copies)
    for i in range(0, 3 * n, copies):
        j = min(i + copies, 3 * n)
        scores = central[i:j].diagonal().sum()
        (rows,) = torch.autograd.grad(scores, u, retain_graph=j < 3 * n)
        yield i // 3, j // 3, rows.view(-1, copies, 3).transpose(0, 1)[: j - i]


@torch.enable_grad()
def graph_response(
    crystal, support, graph, types, evaluate, metadata, *, tile, row_batch, primitive=None
):
    """Evaluate the site energies and differentiate just the primitive rows."""
    n, device = support.n, types.device
    copies = 1
    original = graph
    if metadata.get("row_engine") == "copies":
        copies = 3 * min(n, tile, row_batch)
        graph = _independent(graph, copies)
    basis = torch.as_tensor(graph.atoms, device=device)
    links = torch.as_tensor(graph.links, device=device)
    # Translate the primitive bond itself. Subtracting positions constructed
    # far from the origin needlessly loses digits for skew/unwrapped bases.
    bonds = (
        crystal.positions[support.src] - crystal.positions[support.dst] - support.S @ crystal.cell
    )
    u = torch.zeros((len(basis), 3), dtype=torch.float64, device=device, requires_grad=True)
    vectors = torch.as_tensor(bonds[graph.edges], device=device) + u[links[1]] - u[links[0]]
    values = evaluate(types[basis], links, vectors, graph)
    expected = () if primitive else (graph.roots,)
    if values.shape != expected or values.dtype != u.dtype or not torch.isfinite(values).all():
        raise ValueError("expected finite FP64 energies with the declared reduction")
    # Only the *energy* is per primitive cell. Differentiating that sum
    # would omit the translated terms needed for complete forces and rows.
    if primitive:
        # A local sum over a finite graph includes incomplete boundary
        # energies. They cannot see the displaced atoms, so their derivatives
        # vanish. Obtain the energy value separately on the periodic graph.
        with torch.no_grad():
            e = primitive(types, support, torch.as_tensor(bonds, device=device))
            if e.ndim or e.dtype != u.dtype or not torch.isfinite(e):
                raise ValueError("expected one finite FP64 primitive energy")
            energy = e.item()
    else:
        energy = values[: n * copies : copies].sum().item()
    g = None
    if values.requires_grad:
        (g,) = torch.autograd.grad(values.sum(), u, create_graph=True, allow_unused=True)
    if g is None and len(graph.edges):
        raise ValueError("energy has no differentiable position dependence")
    # An empty graph or an affine energy has zero curvature.
    g = u * 0 if g is None else g + u * 0
    central = g[: n * copies : copies]
    if copies > 1:
        rows_iter = _separate_rows(g, u, n, copies)
        graph = original
        basis = basis[::copies]
    else:
        rows_iter = _rows(central, u, tile, row_batch)
    acc = ImageAccumulator(support, device)
    left = (torch.arange(n, device=device) * support.size + support.size // 2) * n
    right = torch.as_tensor((graph.shifts @ support.out_mult) * n, device=device) + basis
    for lo, hi, rows in rows_iter:
        acc.add(left[lo:hi], right, rows)
    r, b = acc.finish()
    meta = dict(
        metadata,
        energy_eV=energy,
        dtype="float64",
        plan=support.cost(),
        derivative="local total energy, primitive Cartesian rows"
        if primitive
        else "translated site energies, primitive Cartesian rows",
    )
    if row_batch is not None:
        meta.update(row_batch=row_batch, row_engine="copies" if copies > 1 else "vmap")
    return IFCs(crystal, r, b, meta, -central.detach().cpu().numpy())
