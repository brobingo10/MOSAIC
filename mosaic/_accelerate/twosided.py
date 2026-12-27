"""Ordered site product from two representative factors. Experimental FP64 path.

See CARRIER.md and bounded slab construction. This
version consumes the dual of a general unnormalised frame. Decomposition,
copy multiplicities and orientation matrices come from the factor action
restricted to the receiver stabilizer, independently of the message kernel.
"""

from dataclasses import replace

import numpy as np
import torch

from . import Unsupported
from .representations import restricted


def counts(f):
    sizes = np.bincount(f.chosen.numpy() // 3, minlength=len(f.rep))
    mult = np.bincount(f.owner, minlength=len(f.rep))
    return sizes, mult


def planning_bytes(f, layout, width):
    """Bound representation construction before allocating indices or products."""
    h = len(f.g.stabilizer[f.i])
    if (
        width < 1
        or width > 65536
        or not layout
        or any(b.copies <= 0 or b.degree not in range(7) or b.parity not in (-1, 1) for b in layout)
    ):
        raise Unsupported("unqualified representation dimensions")
    dims = [2 * b.degree + 1 for b in layout]
    if sum(b.copies * d for b, d in zip(layout, dims, strict=True)) != width:
        raise Unsupported("factor dimension not covered")
    # Include all products of operation pairs used to check the group law.
    return 8 * (8 * width + 6 * h * h * max(dims) ** 2 + 4 * h * sum(d * d for d in dims))


def forecast(f, bands, budget, tile):
    """Logical MACs, and an upper allowance for kernel payloads, in bytes.

    Does not model PyTorch's allocator or the persistent model/graph/tape.
    Count storage conservatively for one receiver. Tile in whole left slots.
    """
    sizes, mult = counts(f)
    t, h = len(f.rep), len(f.g.stabilizer[f.i])
    k, s = f.width, f.size
    w = int(sizes @ mult)
    d = sum(b.dim**2 for b in bands)
    m = sum(b.dim * b.columns.numel() for b in bands)
    width = sum(b.columns.numel() for b in bands)
    cost = k * k * m + 3 * k * d * (w + h)
    # Coefficients, gather of actions and Cartesian factors, column/row
    # permutations, right layout, immutable matrices and index scratch.
    fixed = 3 * k * width + 4 * width + 3 * w * d + h * (t * (d + 20) + d) + 12 * s + 12 * k
    # At most 3 sampled rows per left slot. Account for GEMM output, layout
    # gathers, correlation, indexed rotation, inflation and scatter scratch.
    each = 6 * width + 6 * k * d + 9 * (8 * s + 2 * h) + 32
    limit = min(tile, t, 64, (budget // 8 - fixed) // each)
    dense = 3 * k * s * width
    result = {
        "slots": s,
        "reps": t,
        "directions": k,
        "stabilizer": h,
        "width": width,
        "dim2": d,
        "copy_mac": k * k * m,
        "apply_mac": 3 * k * w * d,
        "coeff_mac": 3 * k * h * d,
        "pair_mac": cost,
        "dense_mac": dense,
        "current_mac": 9 * t * s * width,
        "full_right_bytes": 24 * s * width,
        "tile": max(0, limit),
        "planned_bytes": 8 * (fixed + max(1, limit) * each),
    }
    if f.invariant or np.any(sizes <= 0) or h <= 1:
        why = "no general frame saving"
    elif limit < 1:
        why = "payload budget"
    elif cost >= dense:
        why = "arithmetic"
    elif dense < 4_000_000 and s * width < 65536:
        why = "small contraction"
    else:
        why = "paired"
    return {**result, "choice": why}


def cosets(f, bands):
    """Rows of L_{ub;pr,vj}. Sum *all* operations mapping u to each image v."""
    sizes, mult = counts(f)
    if f.invariant or np.any(sizes <= 0):
        raise Unsupported("requires a complete Cartesian dual")
    H = f.g.stabilizer[f.i]
    h = len(H)
    Q = torch.as_tensor(f.g.Q[H])
    coeff = torch.cat([b.action.flatten(1) for b in bands], 1)
    dim = coeff.size(-1)
    perm = f.where
    # Equality of slot stabilizers means equality of the full partition
    # h1*u == h2*u. Use a common operation order, even when physical slot
    # indices sort very differently. One coefficient matrix per subgroup.
    _, groups = np.unique(perm == f.rep[:, None], axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    first = np.cumsum(sizes) - sizes
    buckets, rows, columns = [], [], []
    for key in range(int(groups.max()) + 1):
        idx = np.flatnonzero(groups == key)
        proto = idx[0]
        rank, m = int(sizes[proto]), int(mult[proto])
        n, rem = divmod(h, m)
        if rem or np.any(sizes[idx] != rank) or np.any(mult[idx] != m):
            raise ArithmeticError("unequal frames for a common stabilizer")
        ops = perm[proto].argsort(kind="stable").reshape(m, n)
        col = perm[idx[:, None, None], ops[None]]
        if np.any(col != col[:, :, :1]) or not torch.equal(
            f.dual[idx], f.dual[proto].expand(len(idx), -1, -1)
        ):
            raise ArithmeticError("different transporter partitions or duals")
        ix = torch.as_tensor(ops)
        dual = f.dual[proto, :, :rank] / (f.multiplicity * m)
        rot = Q[ix] @ dual
        L = rot.flatten(2).transpose(1, 2) @ coeff[ix]
        if n > 1:
            L /= n
        rows.append((first[idx, None] + np.arange(rank)[None]).ravel())
        columns.append(col[:, :, 0].ravel())
        buckets.append((len(idx), L.view(3 * m, rank * dim).T.contiguous()))
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    if not np.array_equal(np.sort(rows), np.arange(f.width)) or not np.array_equal(
        np.sort(columns), np.arange(f.size)
    ):
        raise ArithmeticError("right transporter partition incomplete")
    return torch.as_tensor(rows), buckets, torch.as_tensor(columns)


def rearrange(x, bands):
    blocks = []
    for b in bands:
        data = x.index_select(1, b.columns.flatten()).view(len(x), *b.columns.shape)
        if b.signs is not None:
            data.mul_(b.signs)
        blocks.append(data)
    return blocks


def correlate(x, y):
    """For each restricted action eliminate copies, retaining both component axes."""
    n, k = len(x[0]), len(y[0])
    D = sum(t.size(1) ** 2 for t in x)
    if D == 1:
        return (x[0][:, 0] @ y[0][:, 0].T).unsqueeze(2)
    z = x[0].new_empty(n, k, D)
    start = 0
    for a, b in zip(x, y, strict=True):
        d = a.size(1)
        block = a.flatten(0, 1) @ b.flatten(0, 1).T
        z[:, :, start : start + d * d].view(n, k, d, d).copy_(
            block.view(n, d, k, d).transpose(1, 2)
        )
        start += d * d
        del block
    return z


def rotate(z, buckets, slots):
    """Apply one small matrix to all samples with the same stabilizer."""
    n, k, dim = z.shape
    pieces = []
    offset = 0
    for t, L in buckets:
        rd = L.size(0)
        width = t * rd // dim
        sub = z[:, offset : offset + width].reshape(n * t, rd)
        values = sub @ L
        pieces.append(values.view(n, -1))
        offset += width
    if offset != k or sum(v.size(1) for v in pieces) != 3 * slots:
        raise ArithmeticError("missing right samples")
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, 1)


def slabs(f, x, y, bands, limit, *, plan=None):
    if (
        limit < 1
        or x.shape != y.shape
        or x.ndim != 2
        or len(x) != f.width
        or x.shape[1] != sum(b.columns.numel() for b in bands)
    ):
        raise ValueError("incompatible factors or tile")
    if (
        x.device != y.device
        or x.device.type not in ("cpu", "cuda")
        or any(t.requires_grad or t.dtype != torch.float64 for t in (x, y))
    ):
        raise ValueError("detached double factors on the same device required")
    order, buckets, columns = cosets(f, bands) if plan is None else plan
    restore = torch.argsort(columns) if plan is None else None
    # Integer support and small representation proofs remain on the host.
    # Send only per-band maps, small coset matrices and the selected duals.
    dual, chosen = f.dual, f.chosen
    if x.is_cuda:
        dev = x.device
        order = order.to(dev)
        if restore is not None:
            restore = restore.to(dev)
        bands = tuple(
            replace(
                b, columns=b.columns.to(dev), signs=b.signs.to(dev) if b.signs is not None else None
            )
            for b in bands
        )
        buckets = [(t, L.to(dev)) for t, L in buckets]
        dual, chosen = dual.to(dev), chosen.to(dev)
    B = rearrange(y.index_select(0, order), bands)
    cuts = np.r_[0, np.cumsum(counts(f)[0])]
    for start in range(0, len(f.rep), limit):
        stop = min(start + limit, len(f.rep))
        slots = slice(start, stop)
        rows = slice(cuts[start], cuts[stop])
        A = rearrange(x[rows], bands)
        z = correlate(A, B)
        values = rotate(z, buckets, f.size)
        del A, z
        if restore is not None:
            values = values.view(len(values), -1, 3).index_select(1, restore).flatten(1)
        if len(values) == 3 * (stop - start):
            padded = values
        else:
            padded = values.new_zeros((3 * (stop - start), values.size(-1)))
            padded[chosen[rows] - 3 * start] = values
        cart = dual[slots] @ padded.view(stop - start, 3, -1)
        yield slots, rows, values, cart.flatten(0, 1)
        del values, padded, cart


def audit_slab(out, a, b):
    error = float((a - b).abs().amax())
    if not np.isfinite(error) or error >= 1e-9:
        raise ArithmeticError(f"pre-scatter product error {error}")
    out.append(error)


class Products:
    """Product policy for a single build. A derivative or audit failure is fatal."""

    def __init__(self, mode, budget):
        if mode not in ("right", "pair", "pair_audit", "pair_force"):
            raise ValueError("unknown product policy")
        self.mode = mode
        self.budget = min(budget, 96 * 2**20)
        self.audit_budget = min(budget, 384 * 2**20)
        self.log = []

    def deposit(self, f, acc, x, y, layout, full_right, tile):
        info = {"site": int(f.i), "layer": f.k}
        paired = False
        if self.mode != "right":
            try:
                setup = planning_bytes(f, layout, x.shape[1])
                if setup > self.budget:
                    raise Unsupported("action construction budget")
                info.update(setup_bytes=setup)
                bands = restricted(f, layout, x.shape[1])
            except Unsupported as why:
                info.update(choice=str(why))
            else:
                info.update(forecast(f, bands, self.budget, tile))
                paired = info["choice"] == "paired" or (
                    self.mode in ("pair_audit", "pair_force")
                    and info["choice"] in ("arithmetic", "small contraction")
                )
        if paired and self.mode == "pair_audit":
            # The explicit right control, indexed copy, restored Cartesian
            # representatives and reference tiles exist only during auditing.
            extra = 8 * (4 * 3 * f.size * x.shape[1] + 18 * info["tile"] * f.size)
            info.update(audit_bytes=info["planned_bytes"] + extra)
            if info["audit_bytes"] > self.audit_budget:
                info.update(choice="explicit audit budget")
                paired = False
        if not paired:
            info.setdefault("choice", "matched right")
            f.deposit(acc, x, full_right(), tile)
        else:
            audit = self.mode == "pair_audit"
            original_x = x
            plan = cosets(f, bands)
            columns = plan[2]
            info.update(coefficient_groups=len(plan[1]))
            if audit:
                expected = full_right()[columns].flatten(0, 1).T
                left_rows = f.dual_rows(original_x).flatten(0, 1)
                before, after = [], []
            left, right = [torch.as_tensor(t) for t in f.p.pairs(f.k, f.i)]
            left = left[f.rep]
            right = right[columns]
            if x.is_cuda:
                left, right = left.to(x.device), right.to(x.device)
            for slots, rows, raw, cart in slabs(
                f, x.detach(), y.detach(), bands, info["tile"], plan=plan
            ):
                if audit:
                    audit_slab(before, raw, original_x[rows] @ expected)
                    audit_slab(after, cart, left_rows[3 * slots.start : 3 * slots.stop] @ expected)
                acc.add(left[slots], right, cart)
                del raw, cart
            if audit:
                info.update(pre=max(before), pre_scatter=max(after))
        info["paired"] = paired
        self.log.append(info)
