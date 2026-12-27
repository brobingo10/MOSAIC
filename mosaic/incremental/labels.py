"""Sparse labelled walks, phase-coloured probes and exact graph tests.

One block per arc, positive Fourier sign in the cell gauge. No point-group
symmetry, implicit supercells, pair products or acoustic equations.
"""

from dataclasses import dataclass

import numpy as np


def checked(a, shape, limit=2**31 - 1):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in "iu" or np.any(a > limit) or np.any(a < -limit):
        raise ValueError("expected integral array of bounded magnitude")
    return a.astype(np.int64, copy=False)


class Walk:
    """S from input -> receiver -> input. Exact for a fixed graph with stays."""

    def __init__(self, n, src, dst, shift, depth):
        if min(n, depth) < 1 or depth != int(depth) or n != int(n):
            raise ValueError("bad size")
        self.n, self.depth = int(n), int(depth)
        self.up = [set() for _ in range(n)]
        self.down = [set() for _ in range(n)]
        for i, j, (x, y, z) in zip(
            checked(src, (len(src),)).tolist(),
            checked(dst, (len(src),)).tolist(),
            checked(shift, (len(src), 3)).tolist(),
            strict=True,
        ):
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError("missing vertex")
            self.up[i].add((j, x, y, z))
            self.down[j].add((i, -x, -y, -z))
        self.symmetric = self.up == self.down

    @staticmethod
    def reach(start, adj, max_dist):
        active = set(start)
        seen = set(active)
        for _ in range(max_dist):
            active = {
                (j, x + a, y + b, z + c) for i, x, y, z in active for j, a, b, c in adj[i]
            } - seen
            if not active:
                break
            seen.update(active)
        return seen

    def row(self, i, power=1):
        if not 0 <= i < self.n or power < 1:
            raise ValueError("invalid walk")
        visit = {(i, 0, 0, 0)}
        if self.symmetric:
            return self.reach(visit, self.up, 2 * self.depth * power)
        for _ in range(power):
            visit = self.reach(visit, self.up, self.depth)
            visit = self.reach(visit, self.down, self.depth)
        return visit

    def labels(self, power=1):
        return Labels(
            self.n,
            np.asarray(
                [(i, *v) for i in range(self.n) for v in sorted(self.row(i, power))], np.int64
            ),
        )


@dataclass
class Labels:
    n: int
    arcs: np.ndarray

    def __post_init__(self):
        self.arcs = checked(self.arcs, (len(self.arcs), 5))
        self.i, self.j, self.r = self.arcs[:, 0], self.arcs[:, 1], self.arcs[:, 2:]
        if self.n < 1 or np.any(self.arcs[:, :2] < 0) or np.any(self.arcs[:, :2] >= self.n):
            raise ValueError("invalid site")
        idx = {tuple(v): k for k, v in enumerate(self.arcs.tolist())}
        if len(idx) != len(self.arcs):
            raise ValueError("repeated label")
        try:
            self.rev = np.fromiter(
                (idx[j, i, -x, -y, -z] for i, j, x, y, z in idx), np.int64, count=len(idx)
            )
            self.onsite = np.asarray([idx[k, k, 0, 0, 0] for k in range(self.n)])
        except KeyError as error:
            raise ValueError("missing reciprocal or onsite") from error
        self.bytes = self.arcs.nbytes + self.rev.nbytes + self.onsite.nbytes

    def __len__(self):
        return len(self.arcs)

    def dense(self, X):
        """Return R and B for the optional MOSAIC dense format. Outside the planner."""
        if X.ndim != 3 or X.shape[0] != len(self) or X.shape[1] != X.shape[2]:
            raise ValueError("bad block shape")
        R, pos = np.unique(self.r, axis=0, return_inverse=True)
        b = X.shape[1]
        B = np.zeros((len(R), self.n, b, self.n, b), X.dtype)
        B[pos.reshape(-1), self.i, :, self.j, :] = X
        return R, B.reshape(len(R), self.n * b, self.n * b)
