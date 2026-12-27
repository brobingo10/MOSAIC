"""Rooted image labels, Cartesian compression and ordered local products."""

import numpy as np
import torch

from .symmetry import representatives


def encoded(p, site, t):
    if np.any(np.abs(t) > p.span):
        raise ArithmeticError("translation outside derivative plan")
    return site + (t @ p.mult) * p.n


def pairs(p, labels):
    a, t = p.decode(labels)
    if len(t) and np.any(np.ptp(t, axis=0) > p.ranges):
        raise ArithmeticError("factor exceeds output range")
    r = t @ p.out_mult
    return torch.as_tensor((a * p.size + p.size // 2 - r) * p.n), torch.as_tensor(r * p.n + a)


def product(acc, labels, A, B, *, indices=None, scale=1.0, tile=128, audit=None):
    """A and B contain three Cartesian rows per slot. Sum every ordered collision."""
    if not len(labels) or not len(A):
        return
    left, right = pairs(acc.plan, labels)
    if indices is not None:
        left = left[indices]
    if len(left) != len(A) or len(right) != len(B):
        raise ArithmeticError("incompatible product slots")
    if A.is_cuda:
        left, right = left.to(A.device), right.to(A.device)
    X, Y = A.flatten(0, 1), B.flatten(0, 1)
    step = min(tile, max(1, 2**18 // len(right)))
    for lo in range(0, len(left), step):
        end = min(len(left), lo + step)
        values = X[3 * lo : 3 * end] @ Y.T
        if audit is not None:
            H, V, errors = audit
            error = float((values - H[3 * lo : 3 * end] @ V.T).abs().max())
            if not error < 1e-9:
                raise ArithmeticError("unframed product mismatch before scatter")
            errors.append(error)
        acc.add(left[lo:end], right, values, alpha=float(scale))
        del values


def slot_perms(p, g, root, labels, ops):
    """Map all slots in the same root frame under its stabilizer."""
    site, t = p.decode(labels)
    a = g.pi[ops[:, None], site]
    r = t @ g.W[ops] + g.b[ops[:, None], site] - g.b[ops, root][:, None, :]
    transformed = encoded(p, a, r)
    order = np.argsort(labels)
    if not np.all(np.sort(transformed, axis=1) == labels[order]):
        raise ArithmeticError("incomplete stabilizer orbit")
    return order[np.searchsorted(labels[order], transformed)]


def fixed_axes(group, ops):
    """Exact dimension by integral character, coordinate basis by a projector."""
    rank, rem = divmod(int(np.trace(group.W[ops], axis1=1, axis2=2).sum()), len(ops))
    if rem or rank not in range(4):
        raise ArithmeticError("bad fixed-space dimension")
    P = group.Q[ops].mean(0)
    if rank == 3:
        axes = np.eye(3)
    elif rank == 0:
        axes = np.empty((3, 0))
    else:
        axes = np.linalg.eigh(P)[1][:, 3 - rank :]
    if np.max(abs(axes @ axes.T - P)) > 2e-13:
        raise ArithmeticError("unverified invariant subspace")
    return axes


class InvariantRows:
    """For trivial feature action, use exactly dim Fix(H_slot) directions."""

    def __init__(self, p, g, root, labels, ops, cache, *, device=None):
        perm = slot_perms(p, g, root, labels, ops)
        unit = int(np.flatnonzero(ops == g.unit)[0])
        self.rep, self.owner, transporter = representatives(perm, unit)
        self.Q = torch.as_tensor(g.Q[ops[transporter]], device=device)
        self.mult = torch.as_tensor(np.bincount(self.owner), dtype=torch.float64, device=device)
        self.full = len(labels)
        basis = np.zeros((len(self.rep), 3, 3))
        chosen = []
        for n, r in enumerate(self.rep):
            subset = ops[perm[:, r] == r]
            key = tuple(subset)
            if key not in cache:
                cache[key] = fixed_axes(g, subset)
            B = cache[key]
            basis[n, :, : B.shape[1]] = B
            chosen.extend(range(3 * n, 3 * n + B.shape[1]))
        self.basis = torch.as_tensor(basis, device=device)
        self.chosen = torch.tensor(chosen, dtype=torch.long, device=device)
        self.cuts = np.searchsorted(np.asarray(chosen), 3 * np.arange(len(self.rep) + 1))
        self.width = len(chosen)

    def sample(self, U):
        return (self.basis.transpose(1, 2) @ U[self.rep]).flatten(0, 1)[self.chosen]

    def at_reps(self, V):
        buf = V.new_zeros((3 * len(self.rep), V.size(-1)))
        buf[self.chosen] = V
        return self.basis @ buf.view(len(self.rep), 3, V.size(-1))

    def expand(self, V):
        return self.Q @ self.at_reps(V)[self.owner]

    def contract(self, acc, labels, L, U, multiplicity):
        left = self.at_reps(L) * self.mult[:, None, None]
        product(acc, labels, left, U, indices=self.rep, scale=multiplicity)


def join(pieces, *, add, width=None, device=None):
    """Union supports, summing when destinations coincide. No atom-only folding."""
    if len(pieces) == 1:
        return pieces[0]
    if not pieces:
        return np.empty(0, dtype=np.int64), torch.zeros(
            (0, 3, width), dtype=torch.float64, device=device
        )
    labels, where = np.unique(np.concatenate([k for k, v in pieces]), return_inverse=True)
    total = width if add else sum(v.size(-1) for k, v in pieces)
    out = pieces[0][1].new_zeros((len(labels), 3, total))
    start = col = 0
    for keys, val in pieces:
        idx = torch.as_tensor(where[start : start + len(keys)], device=out.device)
        if add:
            out.index_add_(0, idx, val)
        else:
            out[idx, :, col : col + val.size(-1)] = val
            col += val.size(-1)
        start += len(keys)
    return labels, out
