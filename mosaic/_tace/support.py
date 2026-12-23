"""Exact per-receiver support in integer cell coordinates, plus resource forecasts."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Support:
    n: int
    src: np.ndarray
    dst: np.ndarray
    S: np.ndarray
    depth: int = 5

    def __post_init__(self):
        n = self.n
        if min(n, self.depth) <= 0 or not len(self.src):
            raise ValueError("empty support")
        if (
            self.src.shape != self.dst.shape
            or self.S.shape != (len(self.src), 3)
            or not np.isfinite(self.S).all()
            or np.any(abs(self.S) > 100000)
            or not np.array_equal(self.S, np.rint(self.S))
            or min(self.src.min(), self.dst.min()) < 0
            or max(self.src.max(), self.dst.max()) >= n
        ):
            raise ValueError("invalid graph")
        self.S = self.S.astype(np.int64)
        self.edges = [np.flatnonzero(self.dst == i) for i in range(n)]
        self.degree = max(map(len, self.edges))
        if not min(map(len, self.edges)):
            raise ValueError("isolated site")
        self.span = abs(self.S).max(axis=0) * self.depth
        self.dims = 2 * self.span + 1
        self.N = int(np.prod(self.dims)) * n
        if self.N > 20000000:
            raise ValueError("reduce the lattice basis before planning")
        self.mult = np.array([self.dims[1] * self.dims[2], self.dims[2], 1])
        self.rr = self.S @ self.mult * n
        self.first = self.src - self.rr
        self.orders = [[np.array([i], dtype=np.int64) for i in range(n)]]
        self.counts = [[1] * n]
        self.total = [n]
        self.cuts = [np.arange(n + 1)]
        marker = np.zeros(self.N, dtype=bool)
        for k in range(1, self.depth + 1):
            prev = self.orders[-1]
            nxt = []
            for i, edges in enumerate(self.edges):
                own = prev[i]
                for e in edges:
                    marker[prev[self.src[e]] - self.rr[e]] = True
                marker[own] = False
                added = np.flatnonzero(marker)
                marker[added] = False
                added[added // n > (self.N // n) // 2] -= self.N
                nxt.append(np.r_[own, added])
            self.orders.append(nxt)
            self.counts.append(list(map(len, nxt)))
            self.total.append(sum(self.counts[-1]))
            self.cuts.append(np.r_[0, np.cumsum(self.counts[-1])])
        # Tightly pack the final translation differences, not the graph bound.
        self.ranges = np.max(
            [np.ptp(self.decode(row)[1], axis=0) for row in self.orders[-1]], axis=0
        )
        self.out_dims = 2 * self.ranges + 1
        self.out_mult = np.array([self.out_dims[1] * self.out_dims[2], self.out_dims[2], 1])
        self.size = int(np.prod(self.out_dims))
        self.length = self.size * n * n
        if self.length > 2**31 - 1:
            raise ValueError("too large intermediate grid")

    def decode(self, labels):
        a = labels % self.n
        r = labels // self.n
        shift = (r[:, None] + self.span @ self.mult) // self.mult % self.dims - self.span
        if not np.array_equal(shift @ self.mult * self.n + a, labels):
            raise RuntimeError("image label overflow")
        return a, shift

    def slots(self, k, i):
        """Padded sender x input indices and direct displacement columns.
        Missing tangents index a final all-zero element. Prefixes align for
        the skip map. Input label at i = input label at j minus S.
        """
        current = self.orders[k][i]
        lookup = np.full(self.N, len(current), dtype=np.int32)
        lookup[current] = np.arange(len(current))
        edges = self.edges[i]
        col = lookup[self.first[edges]]
        if np.any(col >= len(current)) or not np.array_equal(current[col], self.first[edges]):
            raise ValueError("missing incoming edge")
        if k == 1:
            return col, None
        prev_k = k - 1
        slots = np.full((self.degree, len(current)), self.total[prev_k], np.int32)
        for r, e in enumerate(edges):
            j = self.src[e]
            prev = self.orders[prev_k][j]
            lo, hi = self.cuts[prev_k][j : j + 2]
            pos = lookup[prev - self.rr[e]]
            if np.any(pos >= len(current)):
                raise ValueError("missing input address")
            slots[r, pos] = np.arange(lo, hi)
        return col, slots

    def pairs(self, k, i):
        """Address of block (a,b) is left[a] + right[b]."""
        a, t = self.decode(self.orders[k][i])
        r = t @ self.out_mult
        left = (a * self.size + self.size // 2 - r) * self.n
        right = r * self.n + a
        return left, right

    def cost(self):
        sizes = np.array(self.counts)
        return {
            "n": self.n,
            "edges": len(self.src),
            "degree": self.degree,
            "reached": self.total,
            "per_site_max": sizes.max(axis=1).tolist(),
            "slab_count": self.size,
            "output_bytes": self.length * 9 * 8,
            "all_pairs": int((sizes[1:] ** 2).sum()),
            "coord_pairs": int(9 * (sizes[1:] ** 2).sum()),
            "layer_gather": int((sizes[2:] * self.degree).sum()),
            "host_slots": int((sizes[2:] * self.degree).sum()) * 4,
            "prev_bytes": self.total[-2] * 2304 * 3 * 8,
            "fp64_hidden_peak": max(
                (self.total[k] + self.total[k - 1]) * 2304 * 3 * 8 for k in range(1, self.depth)
            ),
        }
