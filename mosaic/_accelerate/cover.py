"""Build a smaller input with the original backend, then lift signed blocks.

Adapted from primitive_cover.py. Support and the non-reduced
model interface are checked before launching the smaller derivative.
"""

import numpy as np

from mosaic import Crystal, IFCs

from . import Unsupported
from .lattice import Cover
from .symmetry import bond_vectors


def _edges(p):
    return list(zip(p.dst, p.src, -p.S, strict=True))


def check_cover(c, p, support, *, work_bytes=None, verify_vectors=False):
    """Every big-cell destination receives exactly its primitive edge multiset."""
    if work_bytes is not None:
        # primitive() tries one origin per member of the rarest species.
        # Its exact integer comparison cost depends on their count.
        rare = int(np.unique(c.numbers, return_counts=True)[1].min())
        if len(c) * rare > 1 << 20 or 216 * p.length > work_bytes:
            raise Unsupported("translation search or output budget")
    elif len(c) > 256:
        raise Unsupported("translation search budget")
    cv = Cover(c.to_ase())
    if cv.m == 1:
        raise Unsupported("no smaller exact period")
    little = Crystal.from_ase(cv.little)
    if np.linalg.svd(little.cell, compute_uv=False).min() < 0.5:
        raise Unsupported("primitive cell poorly conditioned for the release")
    q, _ = support(little)
    if q.depth != p.depth:
        raise Unsupported("nonlocal depth declaration")
    if work_bytes is not None:
        # Each primitive block creates m addresses, signed translations,
        # inverse ranks and a sort workspace. Include the host result,
        # a sorted copy and validation separately.
        addresses = cv.m * q.length
        if 216 * p.length + 256 * addresses > work_bytes:
            raise Unsupported("translation lift workspace")
    keys = sorted((int(i), int(j), *map(int, r)) for i, j, r in _edges(q))
    image = sorted((cv.rep[i], cv.rep[j], *(r @ cv.W + cv.b[j] - cv.b[i])) for i, j, r in _edges(p))
    if image != sorted(keys * cv.m):
        raise Unsupported("primitive graph does not cover the original graph")
    # The exact translation can change the order of FP64 additions for a
    # bond crossing a cell face. Certify the evaluated vectors together
    # with the labels on every route using this bond convention. Keep the
    # same requirement for existing callers with a work budget.
    verify = verify_vectors or work_bytes is not None
    big = bond_vectors(c, p) if verify else [()] * len(p.src)
    small = bond_vectors(little, q) if verify else [()] * len(q.src)
    # Check locally too, so matching a global multiset cannot hide a missing edge.
    for i in range(p.n):
        row = sorted(
            (cv.rep[p.src[e]], *(-p.S[e] @ cv.W + cv.b[p.src[e]] - cv.b[i]), *big[e])
            for e in p.edges[i]
        )
        target = sorted((q.src[e], *-q.S[e], *small[e]) for e in q.edges[cv.rep[i]])
        if row != target:
            raise Unsupported("incorrect translated receiver")
    return cv, little


def lift(c, p, meta, cv, small):
    """Inject all nonzeros, retaining both signs and always the origin slab."""
    raw = small.B.reshape(-1, cv.n, 3, cv.n, 3).transpose(0, 1, 3, 2, 4)
    z, a, b = np.nonzero(np.any(raw, axis=(3, 4)))
    i = cv.copy[a]
    t = small.R[z, None, :] + cv.b[i]
    keys = cv.key(t @ cv.adj % cv.m)
    j = cv.target[b[:, None], np.searchsorted(cv.keys[0], keys)]
    T = (t - cv.b[j]) @ cv.adj // cv.m
    if not np.array_equal(T @ cv.W + cv.b[j], t) or np.any(abs(T) > p.ranges):
        raise ArithmeticError("bad target coset or lift")
    labels = T.reshape(-1, 3)
    r, idx = np.unique(np.vstack([labels, -labels, [[0, 0, 0]]]), axis=0, return_inverse=True)
    idx = idx.reshape(-1)[: len(labels)].reshape(i.shape)
    B = np.zeros((len(r), cv.N, 3, cv.N, 3))
    B[idx, i, :, j, :] = raw[z, a, b][:, None, :, :]
    if np.count_nonzero(np.any(B, axis=(2, 4))) != cv.m * len(z):
        raise ArithmeticError("collision in signed cover")
    meta.update(
        energy_eV=small.metadata["energy_eV"] * cv.m,
        derivative="primitive translation lift",
        period=cv.m,
        primitive_n=cv.n,
        subengine=small.metadata["engine"],
        identical_masses=bool(cv.same_mass),
        plan=p.cost(),
        W=cv.W.tolist(),
    )
    return IFCs(c, r, B.reshape(len(r), 3 * cv.N, 3 * cv.N), meta, small.forces[cv.rep])
