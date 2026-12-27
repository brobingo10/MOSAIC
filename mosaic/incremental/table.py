"""Signed block assembly for terminal partitions and two-sided edits."""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from mosaic import Crystal
from mosaic._comparison import maximum


def pair_rows(index, wrap):
    """Keep two occurrences of one input in different images independent."""
    R = wrap[:, None, :, :] - wrap[:, :, None, :]
    return np.concatenate(
        [
            np.broadcast_to(index[:, :, None], R.shape[:-1])[..., None],
            np.broadcast_to(index[:, None, :], R.shape[:-1])[..., None],
            R,
        ],
        axis=3,
    )


@dataclass
class Sparse:
    crystal: Crystal
    plan: SimpleNamespace
    X: np.ndarray
    energy: float
    forces: np.ndarray

    def __post_init__(self):
        a = self.plan.labels
        if np.any(np.diff(a.i) < 0) or self.X.shape != (len(a), 3, 3):
            raise ValueError("ordered arc table required")
        self.rows = np.r_[0, np.flatnonzero(np.diff(a.i)) + 1]
        if len(self.rows) != self.plan.n:
            raise ValueError("site without support")


class Table:
    def __init__(self, p):
        self.p = p
        self.labels = p.walk.labels()
        self.X = np.zeros((len(self.labels), 3, 3))
        self.where = {tuple(v): i for i, v in enumerate(self.labels.arcs.tolist())}
        self.forces = np.zeros((p.n, 3))
        self.E = []
        self.removed = {}

    def add(self, piece, scale=1):
        if scale not in (-1, 1) or piece.arcs.shape != (len(piece.X), 5):
            raise ValueError("invalid partial sum")
        self.E.append(scale * piece.energy)
        self.forces[piece.indices] += scale * piece.forces
        ids = np.fromiter(
            (self.where.get(tuple(a), -1) for a in piece.arcs.tolist()),
            dtype=np.int64,
            count=len(piece.X),
        )
        keep = ids >= 0
        for t in np.flatnonzero(~keep):
            u = tuple(piece.arcs[t])
            self.removed[u] = self.removed.get(u, 0.0) + scale * piece.X[t]
        np.add.at(self.X, ids[keep], scale * piece.X[keep])

    def finish(self):
        removed_max = max((maximum(b) for b in self.removed.values()), default=0.0)
        energy = math.fsum(self.E)
        if removed_max >= 1.0e-8 or not all(
            np.isfinite(v).all() for v in (self.X, self.forces, energy, *self.removed.values())
        ):
            raise ArithmeticError("uncancelled structural zero or nonfinite field")
        # Every entry allowed by the new graph remains. No thresholding.
        plan = SimpleNamespace(n=self.p.n, labels=self.labels)
        fc = Sparse(self.p.crystal, plan, self.X, energy, self.forces)
        stats = {
            "removed": len(self.removed),
            "removed_residual": removed_max,
            "blocks": len(self.X),
            "nonzero": int(np.sum(np.any(self.X != 0, axis=(1, 2)))),
            "asr": maximum(np.add.reduceat(self.X, fc.rows, axis=0)),
            "reciprocity": maximum(self.X - self.X[self.labels.rev].transpose(0, 2, 1)),
        }
        return fc, stats
