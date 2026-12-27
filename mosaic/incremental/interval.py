"""Sparse input-image planning and separable scatter addresses.

Every local product still runs. A column needs one integer for its input
orientation. Each scatter remains an outer broadcasted integer sum.
"""

import numpy as np

from .labels import Walk, checked


def upper(a):
    return int(np.max(abs(a), initial=0))


class Layout:
    def __init__(self, labels, code):
        n = labels.n
        m, d, h = code
        self.d = d = checked(d, (3,))
        self.h = h = checked(h, (n,))
        if 3 * upper(d) * upper(labels.r) + 2 * upper(h) >= 2**60:
            raise ValueError("unverified label range")
        self.m = m
        self.labels = labels
        i = labels.i
        v = h[labels.j] - h[i] + labels.r @ d
        self.extra = None
        if m is None:
            # Every row has its own zero.
            a, b = np.zeros(n, np.int64), np.zeros(n, np.int64)
            np.minimum.at(a, i, v)
            np.maximum.at(b, i, v)
            widths = b - a + 1
            if upper(widths) * n >= 2**60:
                raise ValueError("address overflow")
            self.zero = np.cumsum(widths) - widths - a
            self.index = self.zero[i] + v
            self.length = int(widths.sum())
        else:
            if not isinstance(m, (int, np.integer)) or m < 1 or n * (2 * int(m) - 1) >= 2**60:
                raise ValueError("invalid modulus")
            m = self.m = int(m)
            self.zero = np.arange(n) * (2 * m - 1) + m - 1
            self.index = self.zero[i] + v % m
            keep = np.flatnonzero(v % m)
            self.extra = (keep, self.index[keep] - m)
            self.length = n * (2 * m - 1)
        if (
            self.index.min() < 0
            or self.index.max() >= self.length
            or len(set(self.index.tolist())) != len(labels)
        ):
            raise ValueError("non-injective interval code")
        self.bytes = (
            labels.bytes
            + self.index.nbytes
            + self.zero.nbytes
            + h.nbytes
            + d.nbytes
            + (sum(x.nbytes for x in self.extra) if self.extra is not None else 0)
        )

    def keys(self, i, T):
        if 3 * upper(self.d) * upper(T) + upper(self.h) >= 2**60:
            raise ValueError("input label overflow")
        r = self.h[i] + T @ self.d
        if self.m is not None:
            r %= self.m
        return self.zero[i] - r, r

    def gather(self, grid, *, quadratic):
        if grid.shape != (self.length, 9):
            raise ValueError("expected block grid")
        X = grid[self.index].reshape(-1, 3, 3)
        if self.extra is not None:
            keep, idx = self.extra
            X[keep] += grid[idx].reshape(-1, 3, 3)
        if quadratic:
            X = 0.5 * (X + X[self.labels.rev].transpose(0, 2, 1))
        if not np.isfinite(X).all():
            raise ArithmeticError("nonfinite block")
        return X


def _order(row):
    i, x, y, z = row
    # Stock uses sorted flat indices followed by the wrapped negative tail.
    return (x, y, z) < (0, 0, 0), x, y, z, i


def _shift(row, delta):
    x, y, z = delta
    return [(j, a - x, b - y, c - z) for j, a, b, c in row]


def _arcs(src, dst, S):
    return set(zip(src.tolist(), dst.tolist(), map(tuple, S.tolist()), strict=True))


class Plan:
    """Sparse prefix rows and lookup maps for the stock OMAT image kernels."""

    def __init__(self, n, src, dst, S, depth, code=None, *, allow_empty_receivers=False):
        walk = Walk(n, src, dst, S, depth)
        self.n, self.depth = n, depth
        self.src = src = np.asarray(src, np.int64)
        self.dst = dst = np.asarray(dst, np.int64)
        self.S = S = np.asarray(S, np.int64)
        self._arcs = _arcs(src, dst, S)
        if len(self._arcs) != len(S):
            raise ValueError("repeated edge")
        self.edges = [[] for _ in range(n)]
        for e, j in enumerate(dst):
            self.edges[j].append(e)
        self.edges = [np.asarray(a, np.int64) for a in self.edges]
        self.degree = max(map(len, self.edges))
        if not allow_empty_receivers and any(not len(a) for a in self.edges):
            raise ValueError("empty receiver")
        self.labels = walk.labels()
        if code is None:
            raise ValueError("require an explicit signed box")
        self.layout = Layout(self.labels, code)
        prev = [[(i, 0, 0, 0)] for i in range(n)]
        self.counts = [[1] * n]
        self.orders = [prev]
        self.maps, self.address = [None], []
        self.address.append(
            [self.layout.keys(np.array([i]), np.zeros((1, 3), int)) for i in range(n)]
        )
        delta = S.tolist()
        for k in range(1, depth + 1):
            current, calls, pairs = [], [], []
            for i, edges in enumerate(self.edges):
                input_rows = [_shift(prev[src[e]], delta[e]) for e in edges]
                added = {x for row in input_rows for x in row} - set(prev[i])
                order = prev[i] + sorted(added, key=_order)
                lookup = dict(zip(order, range(len(order)), strict=True))
                col = np.array([lookup[row[0]] for row in input_rows], np.int64)
                ids = (
                    []
                    if k == 1
                    else [np.array([lookup[x] for x in row], np.int64) for row in input_rows]
                )
                raw = np.asarray(order, np.int64)
                pairs.append(self.layout.keys(raw[:, 0], raw[:, 1:]))
                calls.append((col, ids))
                current.append(order)
            self.maps.append(calls)
            self.address.append(pairs)
            self.orders.append(current)
            self.counts.append(list(map(len, current)))
            prev = current
        self.total = [sum(v) for v in self.counts]
        self.cuts = [np.r_[0, np.cumsum(v)] for v in self.counts]
        # Safe precomputed IDs for the four ordered terms of each bond.
        s, t = self.layout.keys(src, np.zeros_like(S))
        u, v = self.layout.keys(dst, S)
        self.edge_ids = (u + v, s + t, u + t, s + v)

    def pairs(self, k, i):
        return self.address[k][i]

    def gather(self, k, i):
        return self.maps[k][i]
