"""Representative frames shared by equivariant site derivatives and TACE."""

from functools import lru_cache

import numpy as np
import torch

from .certify import QUARTER, monomial
from .images import fixed_axes, slot_perms
from .symmetry import representatives


@lru_cache(maxsize=128)
def feature_map(sectors, s, quarter, inversion=False):
    order = []
    weights = []
    offset = 0
    for mult, l in sectors:
        idx, factor = monomial(l, s, quarter)
        if inversion and l % 2:
            factor = -factor
        order.append((idx + len(idx) * np.arange(mult)[:, None] + offset).reshape(-1))
        weights.append(np.tile(factor, mult))
        offset += mult * len(idx)
    return (
        torch.as_tensor(np.concatenate(order), dtype=torch.long),
        torch.as_tensor(np.concatenate(weights), dtype=torch.float64),
    )


def rotate(g, op, x, sectors):
    """Transform row features. Scalar or polar sectors for full metric groups."""
    if op == g.unit or sectors is None or all(l == 0 for m, l in sectors):
        return x
    if x.size(-1) != sum(m * (2 * l + 1) for m, l in sectors):
        raise ArithmeticError("hidden representation width mismatch")
    q = g.Q[op]
    if g.kind in ("proper_signs", "proper_axes", "signs", "axes"):
        inversion = g.kind in ("signs", "axes") and np.linalg.det(q) < 0
        if inversion:
            q = -q
        quarter = bool(q[0, 2])
        s = np.diag(q @ QUARTER.T if quarter else q).astype(int)
        keys = (sectors if isinstance(sectors, tuple) else tuple(sectors), tuple(s), quarter)
        idx, w = feature_map(*keys, inversion)
        return (x.index_select(-1, idx.to(x.device)) if quarter else x) * w.to(x.device)
    y = []
    start = 0
    for m, l in sectors:
        end = start + m * (2 * l + 1)
        block = x[..., start:end]
        if l == 1:
            block = (
                block.reshape(*x.shape[:-1], m, 3) @ torch.as_tensor(q.T, device=x.device)
            ).flatten(-2)
        elif l != 0:
            raise ValueError("uncertified angular action for this point group")
        y.append(block)
        start = end
    return torch.cat(y, -1)


def transport(g, op, x, sectors):
    return (
        rotate(g, op, torch.as_tensor(g.Q[op], device=x.device) @ x, sectors) if op != g.unit else x
    )


class SlotFrame:
    """Compress the left variation of scalar local curvature by a dual frame.

    Continuing features require a separately declared representation. No feature
    transformation is used by the dual contraction itself.
    """

    def __init__(self, g, p, k, i, *, directions=True, invariant=False):
        self.invariant = invariant
        self.g, self.i, self.k, self.p = g, i, k, p
        H = g.stabilizer[i]
        labels = p.orders[k][i]
        perm = slot_perms(p, g, i, labels, H)
        unit = int(np.flatnonzero(H == g.unit)[0])
        self.rep, self.owner, h = representatives(perm, unit)
        self.transport = H[h]
        # Every transporter, for the independent two-sided product experiment.
        self.where = perm[:, self.rep].T
        self.multiplicity = g.order // len(H)
        self.size = len(labels)
        n = len(self.rep)
        seeds = np.zeros((n, 3, 3))
        dual = np.zeros_like(seeds)
        inverse = np.zeros_like(seeds)
        restore = np.zeros_like(seeds[:, :, 0], dtype=np.int64)
        ops = np.zeros_like(restore)
        chosen = []
        self.histogram = [0, 0, 0, 0]
        for m, r in enumerate(self.rep):
            subset = H[perm[:, r] == r]
            key = tuple(subset), directions, invariant
            if key not in g.duals:
                if invariant:
                    d = fixed_axes(g, subset)
                    v = d.T
                    frame = None
                elif not directions:
                    d = v = np.eye(3)
                    frame = None
                else:
                    frame = g.frame(subset)
                    v = frame.seeds
                    q = g.Q[subset]
                    M = (q @ (v.T @ v) @ q.transpose(0, 2, 1)).mean(0)
                    d = np.linalg.solve(M, v.T)
                    if (
                        np.max(abs((q @ (d @ v) @ q.transpose(0, 2, 1)).mean(0) - np.eye(3)))
                        > 2e-12
                    ):
                        raise ArithmeticError("singular stabilizer frame")
                g.duals[key] = (v, d * (g.order // len(subset)), frame)
            v, d, frame = g.duals[key]
            seeds[m, : len(v)] = v
            dual[m, :, : len(v)] = d
            if not invariant:
                inverse[m] = frame.inverse if directions else np.eye(3)
                ops[m] = frame.op if directions else g.unit
                restore[m] = len(chosen) + (frame.lane if directions else np.arange(3))
            chosen.extend(range(3 * m, 3 * m + len(v)))
            self.histogram[len(v)] += 1
        self.seeds = torch.as_tensor(seeds)
        self.dual = torch.as_tensor(dual)
        self.inverse = torch.as_tensor(inverse)
        self.ops, self.restore = ops, restore
        self.chosen = torch.tensor(chosen, dtype=torch.long)
        self.width = len(chosen)

    def sample(self, X):
        """X has one full Cartesian packet for every representative slot."""
        if len(X) != len(self.rep):
            raise ValueError("wrong number of input slots")
        return (self.seeds.to(X.device) @ X).flatten(0, 1)[self.chosen]

    def dual_rows(self, V):
        padded = V.new_zeros((3 * len(self.rep), V.size(-1)))
        padded[self.chosen] = V
        return self.dual.to(V.device) @ padded.reshape(len(self.rep), 3, -1)

    def recover(self, V, sectors):
        """A transporter for each of the three observed directions."""
        if self.invariant:
            if sectors is not None and any(l for _, l in sectors):
                raise ArithmeticError("nontrivial continuation with a scalar frame")
            padded = V.new_zeros((3 * len(self.rep), V.size(-1)))
            padded[self.chosen] = V
            return self.seeds.mT.to(V.device) @ padded.reshape(len(self.rep), 3, -1)
        obs = V[self.restore]
        for op in np.unique(self.ops):
            if op != self.g.unit:
                mask = self.ops == op
                obs[mask] = rotate(self.g, op, obs[mask], sectors)
        return self.inverse.to(V.device) @ obs

    def expand(self, X, sectors):
        """Expand from representative slots to the full representative receiver."""
        full = X[self.owner]
        for op in np.unique(self.transport):
            if op != self.g.unit:
                selection = self.transport == op
                full[selection] = transport(self.g, op, full[selection], sectors)
        return full

    def receivers(self, X, sectors):
        """Push a full representative tangent onto every site in its orbit."""
        for j in np.unique(self.g.pi[:, self.i]):
            op = self.g.transport[j]
            if op == self.g.unit:
                yield j, X
            else:
                loc = self.g.mapping(self.p, self.k, self.i, [op])[0]
                buf = torch.empty_like(X)
                buf[loc] = transport(self.g, op, X, sectors)
                yield j, buf

    def deposit(self, acc, V, U, tile):
        """Weight the left side only. Must follow with one full group average."""
        left, right = (torch.as_tensor(v, device=V.device) for v in self.p.pairs(self.k, self.i))
        left = left[self.rep]
        A = self.dual_rows(V).flatten(0, 1)
        B = U.flatten(0, 1)
        tile = min(tile, max(1, 2**18 // len(right)))
        for start in range(0, len(left), tile):
            stop = min(start + tile, len(left))
            acc.add(left[start:stop], right, A[3 * start : 3 * stop] @ B.T)
