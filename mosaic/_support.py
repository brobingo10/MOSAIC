"""Exact per-receiver support in integer cell coordinates, plus resource forecasts."""

from dataclasses import dataclass
from math import prod

import numpy as np


class CellLimit(ValueError):
    """No safe neighbor enumeration in the supplied lattice basis."""


def _search_cell(atoms):
    """Find an equivalent basis only when direct enumeration is unsafe."""
    cell = atoms.cell.array
    if np.linalg.svd(cell, compute_uv=False).min() >= 0.5:
        return atoms, None

    from ase.geometry import minkowski_reduce

    from ._accelerate.lattice import dyadics, inv3

    error = "reduce ill-conditioned cell before constructing the graph"
    # A basis with all singular values >= 0.5 must have this much volume.
    if not atoms.pbc.all() or abs(np.linalg.det(cell)) < 0.5**3:
        raise CellLimit(error)
    try:
        reduced, op = minkowski_reduce(cell)
    except (RuntimeError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        raise CellLimit(error) from exc
    # Verify the integer change of basis on the exact FP64 input, including
    # the rounding of the new cell. No positions are wrapped or rescaled.
    old, new = dyadics(cell, reduced)
    change = op.astype(object)
    if (
        op.dtype.kind != "i"
        or inv3(change)[1] != 1
        or not np.array_equal(change @ old, new)
        or np.linalg.svd(reduced, compute_uv=False).min() < 0.5
    ):
        raise CellLimit(error)
    search = atoms.copy()
    search.set_cell(reduced, scale_atoms=False, apply_constraint=False)
    return search, op


def periodic_graph(atoms, cutoff, *, pair_cutoffs=None):
    """Uncapped edges. S is the cell of dst relative to src in x_dst - x_src + S A."""
    from matscipy.neighbours import neighbour_list

    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("expected a positive finite cutoff")
    search, change = _search_cell(atoms)
    i, j, s, d = neighbour_list("ijSd", search, cutoff + 0.5)
    if change is not None:
        # S' A' = (S' U) A. Check all enumerated images, including the
        # cutoff guard shell, before restoring the caller's signed labels.
        s = s.astype(np.int64)
        largest = max(abs(int(k)) for k in change.flat)
        if 3 * int(np.max(abs(s), initial=0)) * largest >= 2**63:
            raise CellLimit("lattice image index overflow")
        original = s @ change
        if not np.array_equal(original @ atoms.cell.array, s @ search.cell.array):
            raise CellLimit("inexact image vectors after lattice reduction")
        s = original
    if np.any(d < 1e-8):
        raise ValueError("coincident atoms or periodic images")
    limit = cutoff if pair_cutoffs is None else pair_cutoffs[atoms.numbers[i], atoms.numbers[j]]
    gaps = np.abs(d - limit)
    gap = float(np.min(gaps, initial=0.5))
    if gap <= 1e-8:
        k = np.argmin(gaps)
        boundary = cutoff if pair_cutoffs is None else limit[k]
        raise ValueError(
            "neighbor at the cutoff, fixed-graph Hessian is ambiguous "
            f"(zero-based atoms {i[k]} -> {j[k]}, image shift={tuple(map(int, s[k]))}, "
            f"distance={d[k]} Å, cutoff={boundary} Å, absolute gap={gap} Å)"
        )
    inside = d < limit
    return i[inside], j[inside], s[inside], gap


@dataclass
class Support:
    """Nested, distinct input images for each receiver and layer.

    A directed edge src -> dst carries the translation S of dst relative
    to src. In a receiver's frame the sender and all its inputs move by -S.
    A previous support is always a prefix, including the receiver at index 0.
    """

    n: int
    src: np.ndarray
    dst: np.ndarray
    S: np.ndarray
    depth: int
    allow_empty_receivers: bool = False

    def __post_init__(self):
        n = self.n
        if min(n, self.depth) <= 0 or (not len(self.src) and not self.allow_empty_receivers):
            raise ValueError("empty support")
        if (
            self.src.shape != self.dst.shape
            or self.S.shape != (len(self.src), 3)
            or not np.isfinite(self.S).all()
            or np.any(abs(self.S) > 100000)
            or not np.array_equal(self.S, np.rint(self.S))
            or np.any((self.src < 0) | (self.src >= n))
            or np.any((self.dst < 0) | (self.dst >= n))
        ):
            raise ValueError("invalid graph")
        self.S = self.S.astype(np.int64)
        self.edges = [np.flatnonzero(self.dst == i) for i in range(n)]
        self.degree = max(map(len, self.edges))
        if not self.allow_empty_receivers and not min(map(len, self.edges)):
            raise ValueError("isolated site")
        self.span = abs(self.S).max(axis=0, initial=0) * self.depth
        self.dims = 2 * self.span + 1
        self.N = prod(map(int, self.dims)) * n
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
        self.size = prod(map(int, self.out_dims))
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

    def gather(self, k, i):
        """Return direct sender columns and each sender's old-to-new image map."""
        current = self.orders[k][i]
        lookup = np.full(self.N, len(current), dtype=np.int32)
        lookup[current] = np.arange(len(current))
        edges = self.edges[i]
        col = lookup[self.first[edges]]
        if np.any(col >= len(current)) or not np.array_equal(current[col], self.first[edges]):
            raise ValueError("missing incoming edge")
        mapped = []
        if k > 1:
            for e in edges:
                prev = self.orders[k - 1][self.src[e]]
                pos = lookup[prev - self.rr[e]]
                if np.any(pos >= len(current)):
                    raise ValueError("missing input address")
                mapped.append(pos)
        return col, mapped

    def slots(self, k, i):
        """Padded sender x input indices and direct displacement columns.
        Missing tangents index a final all-zero element. Prefixes align for
        the skip map. Input label at i = input label at j minus S.
        """
        col, mapped = self.gather(k, i)
        if k == 1:
            return col, None
        slots = np.full((self.degree, self.counts[k][i]), self.total[k - 1], np.int32)
        for r, (edge, pos) in enumerate(zip(self.edges[i], mapped, strict=True)):
            j = self.src[edge]
            lo, hi = self.cuts[k - 1][j : j + 2]
            slots[r, pos] = np.arange(lo, hi)
        return col, slots

    def pairs(self, k, i):
        """Address of block (a,b) is left[a] + right[b]."""
        a, t = self.decode(self.orders[k][i])
        r = t @ self.out_mult
        left = (a * self.size + self.size // 2 - r) * self.n
        right = r * self.n + a
        return left, right

    def cost(self, hidden_width=None):
        sizes = np.array(self.counts)
        result = {
            "n": self.n,
            "edges": len(self.src),
            "degree": self.degree,
            "reached": self.total,
            "per_site_max": sizes.max(axis=1).tolist(),
            "slab_count": self.size,
            "output_bytes": self.length * 9 * 8,
            "all_pairs": int((sizes[1:] ** 2).sum()),
            "coord_pairs": int(9 * (sizes[1:] ** 2).sum()),
        }
        if hidden_width is not None:
            # For a backend using padded gathers and fixed-width hidden states.
            gather = int((sizes[2:] * self.degree).sum())
            result.update(
                layer_gather=gather,
                host_slots=gather * 4,
                prev_bytes=self.total[-2] * hidden_width * 3 * 8,
                fp64_hidden_peak=max(
                    ((a + b) * hidden_width * 3 * 8 for a, b in zip(self.total, self.total[1:-1])),
                    default=0,
                ),
            )
        return result
