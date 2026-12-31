"""Exact metric and translation primitives adapted from Worker 03, 84cab5f.

Integer rows use Python ints until bounded lattice and lift indices are known.
"""

from fractions import Fraction
from itertools import product
from math import gcd, isqrt, prod

import numpy as np
from ase import Atoms
from ase.geometry import minkowski_reduce

from . import Unsupported


def scalars(v):
    return np.asarray(v, dtype=np.int64)


def dyadics(cell, x):
    """Integer geometry up to one common scale, with Python-int arithmetic."""
    return _scaled(cell, x)[:2]


def _scaled(cell, x):
    vals = np.vstack([cell, x])
    if not np.isfinite(vals).all():
        raise ValueError("nonfinite geometry")
    ratios = [float(z).as_integer_ratio() for z in vals.flat]
    d = max(u for t, u in ratios)
    raw = [t * (d // u) for t, u in ratios]
    scale = gcd(*raw)
    if not scale:
        raise ValueError("zero geometry")
    a = np.array([z // scale for z in raw], dtype=object).reshape(-1, 3)
    return a[:3], a[3:], Fraction(scale, d)


def inv3(a):
    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

    adj = np.array([cross(a[(i + 1) % 3], a[(i + 2) % 3]) for i in range(3)], dtype=object).T
    det = int(a[0] @ adj[:, 0])
    if not det or not np.array_equal(a @ adj, det * np.eye(3, dtype=object)):
        raise ArithmeticError("degenerate integer cell")
    return (adj if det > 0 else -adj), abs(det)


def gram_maps(A, *, cap=32768):
    """Enumerate all integral W with W G W^T = G. Python integers."""
    G = A @ A.T
    adj, mod = inv3(G)
    lists = []
    for i in range(3):
        # Every candidate row w has w G w^T=G_ii. Dual Cauchy bounds its entries.
        M = [isqrt(int(G[i, i] * adj[j, j]) // mod) for j in range(3)]
        if prod(2 * m + 1 for m in M) > cap:
            raise Unsupported("reduce basis before exact symmetry enumeration")
        rows = np.asarray(list(product(*(range(-m, m + 1) for m in M))), dtype=object)
        lists.append(rows[((rows @ G) * rows).sum(1) == G[i, i]])
    for x in lists[0]:
        y = lists[1][lists[1] @ G @ x == G[1, 0]]
        z = lists[2][lists[2] @ G @ x == G[2, 0]]
        for b in y:
            for c in z[z @ G @ b == G[2, 1]]:
                W = np.stack([x, b, c])
                if not np.array_equal(W @ G @ W.T, G):
                    raise ArithmeticError("lattice isometry")
                yield W


def rational_affine(cell, positions, numbers, *, anchor=0):
    A, x = dyadics(cell, positions)
    adj, mod = inv3(A)
    f = x @ adj
    pos = {tuple(row): i for i, row in enumerate(f % mod)}
    if len(pos) != len(positions):
        raise ValueError("coincident sites")
    z = scalars(numbers)
    for W in gram_maps(A):
        # W A=A Q^T, including negative lattice orientations.
        den = mod
        numerator = (adj @ W @ A).T
        if not np.array_equal(numerator @ numerator.T, den**2 * np.eye(3, dtype=object)):
            raise ArithmeticError("nonorthogonal rational action")
        # The rounded matrix is used for numeric transport only.
        Q = np.array([int(a) / den for a in numerator.flat]).reshape(3, 3)
        t = f @ W
        for i in np.flatnonzero(z == z[anchor]):
            y = t + (f[i] - t[anchor])
            pi = scalars([pos.get(tuple(a), -1) for a in y % mod])
            if (pi < 0).any() or not np.array_equal(z[pi], z):
                continue
            b = (y - f[pi]) // mod
            if not np.array_equal((x - x[anchor]) @ numerator.T, den * (x[pi] + b @ A - x[i])):
                raise ArithmeticError("failed rational affine identity")
            b -= b[0].copy()
            if np.max(abs(W)) >= 10**7 or np.max(abs(b)) >= 10**7:
                raise Unsupported("large transport indices")
            yield Q, scalars(W), pi, scalars(b)


def table_for(W, pi, b):
    """Integer W acts in row convention. table[g,h] = g after h."""
    keys = {(w.tobytes(), int(i)): k for k, (w, i) in enumerate(zip(W, pi[:, 0], strict=True))}
    if len(keys) != len(W) or len(W) > 512:
        raise ArithmeticError("repeated or unsupported symmetry class")
    identity = keys[(np.eye(3, dtype=np.int64).tobytes(), 0)]
    table = np.empty((len(W), len(W)), np.int64)
    for g in range(len(W)):
        perm = pi[g][pi]
        lift = b @ W[g] + b[g][pi]
        row = [keys[(w.tobytes(), int(i))] for w, i in zip(W @ W[g], perm[:, 0], strict=True)]
        if not np.array_equal(pi[row], perm) or not np.array_equal(b[row], lift - lift[:, :1]):
            raise ArithmeticError("bad composition of affine lifts")
        table[g] = row
    return identity, table


def row_basis(rows):
    """Three-column row Hermite reduction by invertible integer operations."""
    a = np.array(rows, dtype=object)
    for i in range(3):
        for j in range(i + 1, len(a)):
            while a[j, i]:
                q = a[i, i] // a[j, i]
                a[i], a[j] = a[j].copy(), a[i] - q * a[j]
        if not a[i, i]:
            raise ArithmeticError("translation group lacks rank")
        if a[i, i] < 0:
            a[i] *= -1
        for j in range(i):
            a[j] -= (a[j, i] // a[i, i]) * a[i]
    if np.any(a[3:]):
        raise ArithmeticError("row reduction failed")
    return a[:3]


def exact_float(a, factor):
    entries = [Fraction(int(b)) * factor for b in a.flat]
    floats = [float(t) for t in entries]
    if any(x != f for x, f in zip(entries, floats, strict=True)):
        raise Unsupported("primitive basis not exactly representable in FP64")
    return np.array(floats).reshape(a.shape)


def primitive(a):
    A, X, factor = _scaled(a.cell.array, a.positions)
    adj, mod = inv3(A)
    f = X @ adj
    table = {tuple(t): i for i, t in enumerate(f % mod)}
    z = a.numbers
    if len(table) != len(a):
        raise ValueError("coincident sites")
    # Use the least common species to bound the number of translations tried.
    j = np.argmin(np.bincount(z)[z])
    shifts = []
    for k in np.flatnonzero(z == z[j]):
        copy = (f + f[k] - f[j]) % mod
        if all(tuple(b) in table and z[table[tuple(b)]] == t for b, t in zip(copy, z, strict=True)):
            shifts.append(X[k] - X[j])
    m = len(shifts)
    if not m or len(a) % m:
        raise ArithmeticError("inconsistent translation order")
    if m == 1:
        return (
            a.copy(),
            np.eye(3, dtype=np.int64),
            np.arange(len(a)),
            np.zeros((len(a), 3), np.int64),
        )
    B = row_basis(np.vstack([A, shifts]))
    # Use a shorter basis. The real-valued routine only proposes integer rows.
    _, L = minkowski_reduce(exact_float(B, factor))
    L = np.asarray(L, dtype=np.int64)
    if inv3(L.astype(object))[1] != 1:
        raise ArithmeticError("unchecked basis change")
    B = L @ B
    adj, det = inv3(B)
    if det * m != mod:
        raise ArithmeticError("wrong primitive index")
    if max(np.abs(A @ adj // det).flat) >= 10000:
        raise Unsupported("large supercell transform")
    W = scalars(A @ adj // det)
    if not np.array_equal(W @ B, A):
        raise ArithmeticError("nonintegral period")
    F = X @ adj
    reps = {}
    rep = scalars([reps.setdefault(tuple(x), len(reps)) for x in F % det])
    idx = np.unique(rep, return_index=True)[1]
    if len(idx) * m != len(a) or not np.array_equal(a.numbers[idx][rep], z):
        raise ArithmeticError("primitive orbit species")
    if max(np.abs((F - F[idx][rep]) // det).flat) >= 1000000:
        raise Unsupported("large site offsets")
    b = scalars((F - F[idx][rep]) // det)
    if not np.array_equal(b @ B + X[idx][rep], X):
        raise ArithmeticError("nonintegral lifts")
    little = Atoms(
        numbers=z[idx],
        positions=a.positions[idx],
        cell=exact_float(B, factor),
        masses=a.get_masses()[idx],
        pbc=True,
    )
    return little, W, rep, b


class Cover:
    def __init__(self, a):
        self.a = a
        little, self.W, self.rep, self.b = primitive(a)
        self.little, self.n, self.N = little, len(little), len(a)
        self.adj, self.m = inv3(self.W.astype(object))
        self.adj = scalars(self.adj)
        if self.n * self.m != self.N:
            raise ArithmeticError("index mismatch")
        self.same_mass = np.array_equal(little.get_masses()[self.rep], a.get_masses())
        self.copy = np.stack([np.flatnonzero(self.rep == i) for i in range(self.n)])
        # Character of each integer primitive shift in a finite diagonal indexing cube.
        r = self.b @ self.adj % self.m
        keys = self.key(r)
        self.keys = np.sort(keys[self.copy], axis=1)
        if not np.all(self.keys == self.keys[0]) or len(np.unique(self.keys[0])) != self.m:
            raise ArithmeticError("unsupported cosets")
        self.target = np.take_along_axis(self.copy, np.argsort(keys[self.copy]), axis=1)

    def key(self, r):
        if self.m >= 10**6:
            raise ValueError("cover too large for packed lookup")
        return (r[..., 0] * self.m + r[..., 1]) * self.m + r[..., 2]
