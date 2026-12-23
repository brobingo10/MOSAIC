"""Forward construction of image-labelled TACE force constants.

At every primitive energy center keep analytic tangent rows with explicit
integer input images. Sum the contracted local second variations directly
into (source atom, translation difference, target atom) bins. All centre
translations enter by subtraction, so no supercell or aliasing is involved.
"""

import numpy as np
import torch

from .angular import Grouped, channel_back
from .linearize import channels, require


class Linear:
    """A single-species instance of a frozen equivariant linear Jacobian."""

    def __init__(self, module, kind, dtype):
        w = module.weight.detach()
        if w.ndim > 1:
            w = w[kind]
        self.blocks = []
        L = module.linear
        offset = 0
        for i, ins in enumerate(L.instructions):
            require(ins.i_out == i and ins.i_in >= 0, "multiple incoming linear paths")
            ni, no = ins.path_shape
            size = ni * no
            W = w[offset : offset + size].view(ni, no)
            coeff = (ins.path_weight * W).to(dtype=dtype)
            self.blocks.append((L.irreps_in.slices()[ins.i_in], ni, no, coeff))
            offset += size
        require(offset == len(w) and len(self.blocks) == len(L.irreps_out), "unexpected projection")

    def __call__(self, x):
        out = []
        for sl, ni, no, H in self.blocks:
            part = x[:, sl].reshape(len(x), ni, -1).transpose(1, 2)
            block = (part.reshape(-1, ni) @ H).reshape(len(x), -1, no)
            out.append(block.transpose(1, 2).flatten(1))
        return torch.cat(out, 1)


class Accumulator:
    """Exact support box, padded with zeros. No use of minimum images."""

    def __init__(self, plan, device):
        self.plan = plan
        self.device = device
        self.offset = plan.size // 2 * plan.n
        self.stride = plan.size * plan.n
        self.grid = torch.zeros((plan.length, 9), dtype=torch.float64, device=device)
        self.mult = torch.as_tensor(plan.out_mult * plan.n, device=device)

    def edges(self, j):
        i, k = j.dst, j.src
        s = (j.shift.long() * self.mult).sum(-1)
        for dst, src, img, sign in (
            (i, i, 0, 1.0),
            (k, k, 0, 1.0),
            (i, k, -s, -1.0),
            (k, i, s, -1.0),
        ):
            ids = dst * self.stride + img + self.offset + src
            self.grid.index_add_(0, ids, j.K.flatten(1), alpha=sign)

    def add(self, left, right, Y, alpha=1.0):
        L, R = len(left), len(right)
        ix = (left[:, None] + right[None, :]).flatten()
        self.grid.index_add_(
            0, ix, Y.reshape(L, 3, R, 3).transpose(1, 2).reshape(-1, 9).double(), alpha=alpha
        )

    def mixed(self, jet, k, X):
        # Source j at origin, destination i at +S relative to j.
        p = self.plan
        lr = jet.layers[k - 1]
        for j in range(p.n):
            a, b = p.cuts[k - 1][j : j + 2]
            rows = torch.as_tensor(np.flatnonzero(p.src == j), device=self.device)
            sub = X[a:b].flatten(0, 1)
            mat = lr.B[rows].to(sub.dtype).flatten(0, 1) @ sub.T
            ix = (
                jet.dst[rows] * self.stride
                + self.offset
                - (jet.shift[rows].long() * self.mult).sum(-1)
            )
            ids = torch.as_tensor(p.pairs(k - 1, j)[1], device=self.device)
            self.add(ix, ids, mat, 2.0)
            self.add(
                ix.new_tensor([j * self.stride + self.offset]),
                ids,
                mat.view(-1, 3, len(mat.T)).sum(dim=0),
                -2.0,
            )

    def finish(self):
        p = self.plan
        # The mixed terms were added once, with twice the coefficient.
        # Symmetrization here is part of the exact chain rule.
        H = self.grid.view(p.n, p.size, p.n, 3, 3)
        maxima = H.abs().amax((0, 2, 3, 4))
        require(bool(torch.isfinite(maxima).all()), "nonfinite curvature before image filtering")
        keep = maxima > 0
        keep[p.size // 2] = True
        sel = torch.where(keep | keep.flip(0))[0]
        A = H[:, sel]
        H = 0.5 * (A + A.flip(1).permute(2, 1, 0, 4, 3))
        B = H.permute(1, 0, 3, 2, 4).contiguous().view(-1, 3 * p.n, 3 * p.n)
        R = sel.cpu().numpy()[:, None] // p.out_mult % p.out_dims - p.ranges
        require(np.array_equal(R, -R[::-1]), "image inversion failed")
        return R, B.cpu().numpy()


def matrices(j, lr, k, dtype):
    names = {
        "down": lr.layer.linear_down,
        "mix": lr.layer.linear_nonlinearity,
        "first": lr.prod.coefs[0],
        "second": lr.prod.coefs[1],
        "out": lr.prod.linear,
    }
    if k < len(j.layers):
        nxt = j.layers[k].layer
        names.update(up=nxt.linear_up, skip=nxt.resnetBB)
    kinds = j.attrs.argmax(1).cpu().tolist()
    unique = {i: {name: Linear(m, i, dtype) for name, m in names.items()} for i in set(kinds)}
    return [unique[t] for t in kinds]


def convolution(grouped, i, slots, X, down):
    """All input images affecting one receiver, one angular sector at a time."""
    m = len(slots.T)
    p = m * 3
    out = [None] * len(grouped.tp.irreps_out)
    for sl, u, idx, sz, A in grouped.slices:
        s = X[:, :, sl][slots].view(len(slots), p, 64, u)
        B = s.permute(2, 0, 3, 1).contiguous().view(64, -1, p)
        w = A[i * 64 : i * 64 + 64].transpose(1, 2)
        D = torch.bmm(w, B).permute(2, 0, 1)
        for k, y in zip(idx, D.split(sz, dim=-1)):
            out[k] = y
    return down(torch.cat([t.flatten(1) for t in out], dim=1))


def site_tangent(lr, lin, i, dm, dd, skip, dtype):
    """Local Jacobian and a pair of matrices (A,B) giving A B^T curvature."""
    d = lr.d[i].to(dtype)
    dz = (dm - dd * lr.z[i].to(dtype)) / d
    A = [dd / d]
    B = [-2 * (lr.az[i].to(dtype) * dz).sum(-1, keepdim=True)]
    ai, bi, G, F, R, T = lr.gate
    dx, dy = dz[:, ai], dz[:, bi]
    dg = G[i].to(dtype) * dy + F[i].to(dtype) * dx
    # Combine the 36 components sharing each of 6 gates per channel.
    shifts = [2 * l + 1 for l in range(6)]
    out = 2 * R[i].to(dtype) * dy + T[i].to(dtype) * dx
    B.extend(v.view(len(dz), 64, -1).sum(-1) for v in out.split([s * 64 for s in shifts], -1))
    A.extend(v.view(len(dz), 64, -1)[:, :, 0] for v in dx.split([s * 64 for s in shifts], -1))
    da = lin["mix"](dg)
    op = lr.prod.aces[0]
    a = channels(da, op.irreps_in1).transpose(0, 1)
    A.append(da)
    B.append(channel_back((a @ lr.ace[1][i].to(dtype)).transpose(0, 1), op.irreps_in1))
    q = channel_back((a @ lr.ace[0][i].to(dtype)).transpose(0, 1), op.irreps_out)
    h = lin["out"](lin["first"](da) + lin["second"](q))
    if skip is not None:
        h[: len(skip)] += skip
    if lr.last:
        A.append(h)
        B.append(h @ lr.readout_K[i].to(dtype))
    return h, torch.cat(A, 1), torch.cat(B, 1)


def direct_part(lr, i, edges, col, dtype):
    p = 1 + len(edges)
    # A TACE neighbor list without duplicate edges. Central site comes first.
    require(
        len(np.unique(col)) == len(edges) and np.min(col) > 0 and max(col) < p,
        "unexpected nearest shell",
    )
    idx = torch.as_tensor(edges, device=lr.J.device)
    c = torch.as_tensor(col, device=lr.J.device)
    data = torch.cat([lr.J[idx], lr.D[idx]], dim=2)
    A = data.new_empty(p, 3, data.size(-1))
    A[0] = data.sum(0)
    A[c] = -data
    return A.to(dtype)


def add_triangular(acc, left, right, A, B, rows, general):
    """Accumulate a real quadratic form using one triangle of image tiles.

    The first 'general' columns have no symmetry, so include their reverse
    explicitly with weight 1/2. The rest are X and X K for symmetric K.
    Diagonal tiles already contain both orientations. For cross tiles the
    reciprocal average in finish() supplies the missing transpose.
    """
    n = len(left)
    require(A.shape == B.shape and len(A) == 3 * n and len(right) == n, "wrong tangent shape")
    require(0 <= general <= A.shape[1] and rows > 0, "bad tile split")
    if n <= rows:
        acc.add(left, right, A @ B.T)
        return
    # Include both orientations of density and gate curvature. Do not
    # mutate stored tangents. Padding aligns GEMM row strides.
    width = A.shape[1] + general
    pad = (-width) % 16

    def factors(a, b, scale):
        z = a.new_empty(len(a), width + pad)
        z[:, : a.shape[1]].copy_(a)
        z[:, a.shape[1] : width].copy_(b[:, :general])
        if scale:
            z[:, :general].mul_(0.5)
            z[:, a.shape[1] : width].mul_(0.5)
        if pad:
            z[:, width:].zero_()
        return z

    P, Q = factors(A, B, False), factors(B, A, True)
    for lo in range(0, n, rows):
        hi = min(n, lo + rows)
        gram = P[3 * lo : 3 * hi] @ Q[3 * lo :].T
        diagonal = 3 * (hi - lo)
        acc.add(left[lo:hi], right[lo:hi], gram[:, :diagonal])
        if hi < n:
            acc.add(left[lo:hi], right[hi:], gram[:, diagonal:], 2.0)
        del gram


@torch.no_grad()
def lift(jet, plan, tile):
    """Propagate all FP64 image columns using the exact graph of the model batch."""
    dev = jet.device
    acc = Accumulator(plan, dev)
    acc.edges(jet)
    prev = skip = None
    for k, lr in enumerate(jet.layers, 1):
        for hess in [lr.ace[1], lr.readout_K] if lr.last else [lr.ace[1]]:
            require(
                bool((hess - hess.transpose(-1, -2)).abs().amax() < 1.0e-10),
                "local Hessian asymmetry",
            )
        if k > 1:
            acc.mixed(jet, k, prev)
        group = Grouped(jet, lr) if k > 1 else None
        linear = matrices(jet, lr, k, torch.float64)
        nxt = residuals = None
        if not lr.last:
            nxt = jet.r.new_empty((plan.total[k] + 1, 3, 2304))
            nxt[-1].zero_()
            residuals = jet.r.new_empty((plan.total[k], 3, 64 if k == 4 else 2304))
        for i in range(plan.n):
            col, send = plan.slots(k, i)
            if k > 1:
                send = torch.as_tensor(send, device=dev)
            a, b = plan.cuts[k][i : i + 2]
            ra, rb = plan.cuts[k - 1][i : i + 2]
            geo = direct_part(lr, i, plan.edges[i], col, torch.float64)
            lin = linear[i]
            aa, bb = [], []
            for lo in range(0, b - a, tile):
                hi = min(b - a, lo + tile)
                if k > 1:
                    dm = convolution(group, i, send[:, lo:hi], prev, lin["down"])
                    residual = skip[ra + lo : min(rb, ra + hi)].flatten(0, 1)
                else:
                    dm = jet.r.new_zeros((3 * (hi - lo), lr.J.size(-1)))
                    residual = None
                dd = dm.new_zeros(len(dm), 1)
                if lo < len(geo):
                    m = geo[lo:hi].flatten(0, 1)
                    dm[: len(m)] += m[:, :-1]
                    dd[: len(m)] = m[:, -1:]
                h, A, B = site_tangent(lr, lin, i, dm, dd, residual, torch.float64)
                aa.append(A)
                bb.append(B)
                if nxt is not None:
                    nxt[a + lo : a + hi] = lin["up"](h).view(hi - lo, 3, -1)
                    residuals[a + lo : a + hi] = lin["skip"](h).view(hi - lo, 3, -1)
            A, B = torch.cat(aa), torch.cat(bb)
            del aa, bb
            left, right = (torch.as_tensor(v, device=dev) for v in plan.pairs(k, i))
            sym = 64 * 36 + (lr.readout_K.size(-1) if lr.last else 0)
            require(A.size(1) == 1 + 64 * 6 + sym, "unexpected gate or ACE layout")
            add_triangular(acc, left, right, A, B, tile, 1 + 64 * 6)
            del A, B
        del group, linear
        prev, skip = nxt, residuals
    return acc.finish()
