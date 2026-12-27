"""Feature coordinates of a *site factor*. Independent of incoming message paths.

Matrices act on columns. A Cartesian-feature packet transforms as Q @ X @ R.T.
Restrict to the actual receiver stabilizer before grouping identical copies.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from . import Unsupported
from .certify import QUARTER, monomial


@dataclass(frozen=True)
class Band:
    start: int
    copies: int
    degree: int
    parity: int
    stride: int

    def columns(self):
        d = 2 * self.degree + 1
        if not (self.copies >= 1 and self.stride >= d > 0 and self.parity in (-1, 1)):
            raise Unsupported("invalid angular band")
        return self.start + np.arange(self.copies)[:, None] * self.stride + np.arange(d)


def contiguous(*layouts, polar=False):
    """Native e3nn blocks. Use polar only for audited scalar/vector physical laws."""
    bands = []
    pos = 0
    for layout in layouts:
        for copies, ir in layout:
            l, p = ir
            if polar:
                if l > 1:
                    raise Unsupported("physical parity unknown above vector order")
                p = (-1) ** l
            d = 2 * l + 1
            bands.append(Band(pos, copies, l, p, d))
            pos += copies * d
    return tuple(bands)


def matrix(Q, kind, degree, parity):
    """Column action in the stored real basis. Never infer reflections from l."""
    if parity not in (-1, 1):
        raise Unsupported("parity must be declared")
    sign = 1 if np.linalg.det(Q) > 0 else -1
    proper = sign * Q
    if degree == 0:
        R = np.ones((1, 1))
    elif degree == 1:
        R = proper
    elif kind in ("proper_signs", "proper_axes", "signs", "axes"):
        turn = bool(proper[0, 2])
        s = np.diag(proper @ QUARTER.T if turn else proper).astype(int)
        if not np.array_equal(proper, np.diag(s) @ (QUARTER if turn else np.eye(3))):
            raise Unsupported("no certified high-degree action for this orientation")
        index, w = monomial(degree, s, turn)
        R = np.eye(len(index))[index] * w[:, None]
    else:
        raise Unsupported("no certified high-degree metric action")
    return R if sign > 0 else parity * R


def components(matrices):
    """Coordinate invariant blocks. Never drop a small nonzero coupling."""
    edges = np.any(matrices != 0, axis=0)
    if not np.array_equal(edges, edges.T):
        raise ArithmeticError("action lacks its inverse")
    left = set(range(len(edges)))
    while left:
        group = {min(left)}
        while True:
            more = set(np.flatnonzero(edges[list(group)].any(0))) - group
            if not more:
                break
            group |= more
        left -= group
        yield np.array(sorted(group))


@dataclass(frozen=True)
class Copies:
    # Each coordinate row runs across the equivalent copies.
    columns: torch.Tensor
    action: torch.Tensor
    signs: torch.Tensor | None

    @property
    def dim(self):
        return len(self.columns)


def align(R, axes):
    """Conjugate the real order-eight two-dimensional blocks by signed permutations.

    Apply the chosen basis change to both factors. A common sign does not
    affect conjugation, so only four two-dimensional cases are needed.
    """
    best = None
    for order in (axes, axes[::-1]) if len(axes) == 2 else (axes,):
        for last in (1, -1) if len(axes) == 2 else (1,):
            signs = np.ones(len(order))
            signs[-1] = last
            part = R[:, order][:, :, order] * (signs[:, None] * signs[None, :])
            part[part == 0] = 0.0
            code = part.tobytes()
            if best is None or code < best[0]:
                best = code, part, order, signs
    return best


def _copies(R, cols, signs):
    columns = torch.from_numpy(np.concatenate(cols).T.copy())
    sign = np.concatenate(signs)
    weights = None if np.all(sign == 1) else torch.from_numpy(sign.T.copy())
    return Copies(columns, torch.from_numpy(R), weights)


def restricted(f, layout, width):
    H = f.g.stabilizer[f.i]
    Q = np.ascontiguousarray(f.g.Q[H])
    table = np.searchsorted(H, f.g.table[np.ix_(H, H)])
    return _restricted(
        f.g.kind, Q.tobytes(), table.astype(np.int64).tobytes(), tuple(layout), width
    )


@lru_cache(maxsize=48)
def _restricted(kind, rotations, products, layout, width):
    """Cache only model-free structure, keyed by all group and packing data."""
    Q = np.frombuffer(rotations, dtype=np.float64).reshape(-1, 3, 3)
    table = np.frombuffer(products, dtype=np.int64).reshape(len(Q), len(Q))
    if width < 1 or width > 65536 or sum(b.copies * (2 * b.degree + 1) for b in layout) != width:
        raise Unsupported("factor dimension not covered")
    entries = {}
    actions = {}
    for band in layout:
        columns = band.columns()
        key = band.degree, band.parity
        if key not in actions:
            R = np.stack([matrix(q, kind, *key) for q in Q])
            d = R.shape[1]
            if not np.allclose(
                R.transpose(0, 2, 1) @ R, np.eye(d), atol=2e-13, rtol=0.0
            ) or not np.allclose(R[:, None] @ R[None, :], R[table], atol=3e-13, rtol=0.0):
                raise Unsupported("feature actions do not form an orthogonal representation")
            actions[key] = R
        R = actions[key]
        for axes in components(R):
            code, part, order, signs = align(R, axes)
            entry = entries.setdefault(code, (part, [], []))
            entry[1].append(columns[:, order])
            entry[2].append(np.broadcast_to(signs, (band.copies, len(order))))
    out = tuple(_copies(*v) for v in entries.values())
    all_ids = torch.cat([b.columns.flatten() for b in out])
    if not torch.equal(all_ids.sort().values, torch.arange(width)):
        raise Unsupported("factor columns overlap or are incomplete")
    return out
