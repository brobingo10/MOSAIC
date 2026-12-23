"""Readable CPU implementation of the image derivative for small PyTorch models."""

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from ase.neighborlist import neighbor_list

from .ifc import Crystal, IFCs


def _neighbors(crystal, cutoff):
    # Here T denotes the sender image *relative to* the center.
    i, j, t, dist = neighbor_list("ijSd", crystal.to_ase(), cutoff + 1.0e-7)
    if not len(i) or np.any(dist < 1.0e-8) or np.any(abs(dist - cutoff) < 1.0e-8):
        raise ValueError("empty graph, coincident sites or ambiguous cutoff")
    edges = [[] for _ in crystal.numbers]
    for a, b, shift, d in zip(i, j, t, dist, strict=True):
        if d < cutoff:
            edges[a].append((int(b), tuple(map(int, shift))))
    if not all(edges):
        raise ValueError("LocalModel requires a neighbor at every site")
    return edges


def _apply(step, features, vectors):
    y = step(features[0], features[1:], vectors).reshape(-1)
    if y.dtype != torch.float64 or not y.numel() or not torch.isfinite(y).all():
        raise ValueError("each step must return a finite FP64 scalar or vector")
    return y


def _local_derivatives(step, features, vectors, adjoint):
    """Features and bond vectors are independent slots for the local derivatives."""
    split = features.numel()
    slots = torch.cat((features.ravel(), vectors.ravel())).detach()

    def f(z):
        return _apply(step, z[:split].view_as(features), z[split:].view_as(vectors))

    j = torch.autograd.functional.jacobian(f, slots)
    k = torch.autograd.functional.hessian(lambda z: adjoint @ f(z), slots)
    return j, k


def _directions(i, edges, width, previous):
    """Columns of the derivative of all local slots, keyed by (atom, Tx, Ty, Tz)."""
    start = width * (1 + len(edges))
    u = defaultdict(lambda: torch.zeros((start + 3 * len(edges), 3), dtype=torch.float64))
    eye = torch.eye(3, dtype=torch.float64)
    for slot, (site, shift) in enumerate([(i, (0, 0, 0)), *edges]):
        x, y, z = shift
        for (a, p, q, r), tangent in previous[site].items():
            u[a, p + x, q + y, r + z][slot * width : (slot + 1) * width] += tangent
        if slot:
            band = slice(start + 3 * (slot - 1), start + 3 * slot)
            u[site, x, y, z][band] += eye
            u[i, 0, 0, 0][band] -= eye
    return list(u), torch.cat(list(u.values()), dim=1)


@dataclass
class LocalModel:
    """Adapter for deterministic PyTorch receiver functions with a common cutoff.

    embedding(Z) gives fixed per-site features, shape (n, width). Each step takes
    (central features, neighbor features, neighbor-minus-center bond vectors)
    and returns one site's new vector. The last step returns scalar energy in eV.
    """

    name: str
    cutoff: float
    embedding: Callable
    steps: Sequence[Callable]

    @torch.enable_grad()
    def build(self, crystal: Crystal) -> IFCs:
        if not self.steps or not np.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("supply steps and a positive finite cutoff")
        n = len(crystal)
        edges = _neighbors(crystal, self.cutoff)
        h = self.embedding(torch.tensor(crystal.numbers.copy())).detach().double()
        if h.ndim != 2 or h.shape[0] != n or not h.shape[1] or not torch.isfinite(h).all():
            raise ValueError("invalid node embedding")
        x = torch.tensor(crystal.positions.copy(), requires_grad=True)
        cell = torch.tensor(crystal.cell.copy())
        neighbors = [[j for j, _ in row] for row in edges]
        vectors = [
            x[neighbors[i]] - x[i] + torch.tensor([t for _, t in row]).double() @ cell
            for i, row in enumerate(edges)
        ]
        # One periodic reverse sweep supplies the downstream energy coefficients.
        states = [h.requires_grad_()]
        for step in self.steps:
            states.append(
                torch.stack(
                    [
                        _apply(step, states[-1][[i, *row]], vectors[i])
                        for i, row in enumerate(neighbors)
                    ]
                )
            )
        if states[-1].shape != (n, 1):
            raise ValueError("last step must give one energy per site")
        energy = states[-1].sum()
        gradients = torch.autograd.grad(energy, [x, *states[1:]], allow_unused=True)
        if gradients[0] is None:
            raise ValueError("energy has no differentiable position dependence")
        forces = -gradients[0].numpy()
        blocks = defaultdict(lambda: np.zeros((3 * n, 3 * n)))
        previous = [{} for _ in range(n)]
        for step, h, adj in zip(self.steps, states[:-1], gradients[1:], strict=True):
            current = []
            if adj is None:
                raise ValueError("a hidden layer is disconnected from the energy")
            for i, row in enumerate(edges):
                j, k = _local_derivatives(step, h[[i, *neighbors[i]]], vectors[i], adj[i])
                labels, u = _directions(i, row, h.shape[1], previous)
                propagated = (j @ u).split(3, dim=1)
                current.append(dict(zip(labels, propagated, strict=True)))
                local = (u.T @ k @ u).numpy()
                for ia, (a, ax, ay, az) in enumerate(labels):
                    for ib, (b, bx, by, bz) in enumerate(labels):
                        blocks[bx - ax, by - ay, bz - az][3 * a : 3 * a + 3, 3 * b : 3 * b + 3] += (
                            local[3 * ia : 3 * ia + 3, 3 * ib : 3 * ib + 3]
                        )
            previous = current
        return IFCs(
            crystal,
            list(blocks),
            np.stack(list(blocks.values())),
            {
                "backend": "mosaic.local",
                "model": self.name,
                "layers": len(self.steps),
                "energy_eV": energy.item(),
                "cutoff_A": float(self.cutoff),
                "dtype": "float64",
            },
            forces,
        )
