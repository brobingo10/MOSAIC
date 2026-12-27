"""Trivial feature action in the two-sided site product.

An arbitrary invariant row can be rooted at an atom, directed edge or angle.
The image orbits may have zero, one, two or three fixed directions.
"""

import numpy as np
import torch

from .images import encoded, pairs


def allowance(orbit, width, budget, *, audit=False):
    """Conservative contraction payload. The external cap still governs the program."""
    u, s, r = len(orbit.rep), orbit.full, orbit.width
    if not r or r >= 3 * s or width <= 0:
        return 0
    current = 9 * u * s * width
    if not audit and (current < 8_000_000 or r * r * width + 27 * r * s >= current):
        return 0
    fixed = 8 * ((9 * u + r) * width + 10 * s + 4 * r)
    if audit:
        fixed += 8 * (9 * s + 6 * u) * width
    per_slot = 8 * (9 * r + 9 * 8 * s + 54 * u + 72)
    return max(0, min(64, u, (min(96 * 2**20, budget) - fixed) // per_slot))


def sampled_input(tape, op, loc, row):
    """Gather only the slots needed for the right contraction."""
    sources = []
    for field, index, shift in op.inputs:
        j = index[row]
        rows = field.rows
        pos = rows.owner[j]
        keys, values = field.tangent[pos]
        h = rows.op[j]
        if h != tape.g.unit or np.any(shift[row]):
            i, t = tape.p.decode(keys)
            i, t = tape.g.apply(h, rows.root[rows.rep[pos]], i, t)
            keys = encoded(tape.p, i, t + shift[row])
        sources.append((keys, values, h))
    count = sum(len(x[0]) for x in sources)
    if not count or not tape.audit and 9 * count**2 * op.x.size(1) < 8_000_000:
        return None
    if len(sources) == 1:
        labels = sources[0][0]
        inv = np.arange(len(labels))
    else:
        labels, inv = np.unique(np.concatenate([x[0] for x in sources]), return_inverse=True)
        inv = inv.reshape(-1)
    orbit = tape._orbit(op.rows, loc, row, labels)
    tile = allowance(orbit, op.x.size(1), tape.product_budget, audit=tape.audit)
    if not tile:
        return None
    # All indices are labels in the target row's frame. Missing inputs contribute zero.
    reps = op.x.new_zeros((len(orbit.rep), 3, op.x.size(1)))
    start = col = 0
    reverse = np.empty(len(labels), dtype=np.int64)
    for keys, values, h in sources:
        reverse.fill(-1)
        reverse[inv[start : start + len(keys)]] = np.arange(len(keys))
        pos = reverse[orbit.rep]
        mask = pos >= 0
        picked = values[pos[mask]]
        if h != tape.g.unit:
            picked = torch.as_tensor(tape.g.Q[h], device=picked.device) @ picked
        end = col + values.size(2)
        reps[mask, :, col:end] = picked
        col = end
        start += len(keys)
    if col != op.x.size(1):
        raise ArithmeticError("incomplete invariant feature coordinates")
    V = (orbit.basis.mT @ reps).flatten(0, 1)[orbit.chosen]
    U = None
    if tape.audit:
        full, U = tape._gather(op, row)
        if not np.array_equal(full, labels):
            raise ArithmeticError("wrong sampled support order")
    return labels, U, V, orbit, tile


def contract(acc, labels, orbit, H, V, mult, tile, *, original=None):
    """Deposit the ordered product while both factors are still sampled."""
    if tile <= 0 or H.shape != V.shape or len(H) != orbit.width or len(labels) != orbit.full:
        raise ValueError("invalid invariant contraction")
    left, right = pairs(acc.plan, labels)
    left = left[orbit.rep]
    if H.is_cuda:
        left, right = left.to(H.device), right.to(H.device)
    cuts = orbit.cuts
    error = 0.0
    if original is not None:
        control = orbit.at_reps(H) * orbit.mult[:, None, None]
    for start in range(0, len(left), tile):
        stop = min(len(left), start + tile)
        section = slice(start, stop)
        rows = slice(cuts[start], cuts[stop])
        if rows.start == rows.stop:
            continue
        gram = H[rows] @ V.T
        # The right map E is applied only after eliminating all feature columns.
        z = orbit.expand(gram.T).flatten(0, 1).T
        padded = z.new_zeros((3 * (stop - start), z.size(-1)))
        padded[orbit.chosen[rows] - 3 * start] = z
        block = orbit.basis[section] @ padded.view(stop - start, 3, -1)
        block *= orbit.mult[section, None, None]
        result = block.flatten(0, 1)
        if original is not None:
            need = control[section].flatten(0, 1) @ original.flatten(0, 1).T
            diff = float((result - need).abs().max())
            if not diff < 1e-9:
                raise ArithmeticError("invariant pre-scatter mismatch")
            error = max(error, diff)
        acc.add(left[section], right, result, alpha=float(mult))
    return error
