"""pinned two-layer MACE-OMAT experiment with one shared radial / angular graph.

The receiver state at the layer boundary is split into equal-value leaves.
Its cotangent is reconstructed before collapsing the periodic reverse pass.
The numerical Hessian sees independent sender states at fixed geometry.
"""

from types import SimpleNamespace

import torch
from torch.autograd import grad
from torch.nn.functional import one_hot

from mosaic import _omat as stock
from mosaic.checkpoints import OMAT_MEDIUM

from ._images import Grid, Images


def layer(j, k, h):
    """Only the two density interactions of OMAT-0 medium are supported here."""
    b = j.model
    op, product = b.interactions[k], b.products[k]
    if (
        stock._name(op)
        != ("RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock")[k]
        or not hasattr(op, "density_fn")
        or getattr(product, "use_agnostic_product", False)
    ):
        raise ValueError("unexpected OMAT architecture")
    w = op.conv_tp_weights(j.radial)
    rho = torch.tanh(op.density_fn(j.radial).square())
    if j.cutoff is not None:
        w = w * j.cutoff
        rho = rho * j.cutoff
    x = op.linear_up(h)[j.src]
    m = op.conv_tp(x, j.angular, w)
    total = stock.aggregate(m, j.dst, j.n)
    d = 1 + stock.aggregate(rho, j.dst, j.n)
    z = op.linear(total) / d
    skip = stock.ElementLinear(op.skip_tp)
    features = op.reshape(z if k else skip(z, j.attrs))
    c, width = features.shape[-2:]
    values, derivatives = [], []
    delta = (features - features.detach()).reshape(-1, width, 1)
    for path in product.symmetric_contractions.contractions.children():
        base, jac, half = stock.Factored(path).coefficients(features, j.attrs)
        values.append((base + torch.bmm(jac, delta)).view(j.n, -1))
        derivatives.append((jac.view(j.n, c, -1, width), half.view(j.n, c, -1, width, width)))
    core = torch.cat(values, dim=1)
    y = product.linear(core)
    if k and product.use_sc:
        y = y + skip(h, j.attrs)
    part = b.readouts[k](y, j.heads)[:, j.head_index]
    inter = SimpleNamespace(
        layer=op,
        product=product,
        residual=bool(k),
        skip=skip,
        gate_input=None,
        x=x,
        m=m,
        rho=rho,
        z=z,
        d=d,
        total=total,
        ops=derivatives,
        core=core,
        k=k,
        angular=j.angular.detach(),
        weights=w.detach(),
        channels=c,
        width=width,
    )
    return inter, y, part


def local_hessian(lr, adj):
    """Convert the exact cubic-product second differential only after the adjoint."""
    lr.az = adj[lr.z].detach()
    lr.z, lr.d = lr.z.detach(), lr.d.detach()
    hess = []
    shift = 0
    for jac, half in lr.ops:
        width = lr.channels * jac.size(2)
        a = adj[lr.core][:, shift : shift + width].reshape(*jac.shape[:-1])
        hess.append(2 * (a[:, :, :, None, None] * half).sum(2))
        shift += width
    if shift != lr.core.size(1):
        raise ArithmeticError("omitted OMAT product channel")
    lr.hess = sum(hess)
    stock.check(lr.hess, lr.hess.mT)
    lr.jac = [a for a, _ in lr.ops]
    del lr.ops, lr.core, lr.x, lr.m, lr.total, lr.rho


def derivatives(j, pair, energy, first, old):
    # `energy` sees the second-layer input as an independent leaf. The sole
    # severed derivative path is restored with its fixed periodic cotangent.
    (seed,) = grad(energy, old, retain_graph=True)
    inputs = [j.r, pair, *[a for lr in j.layers for a in (lr.total, lr.d, lr.z, lr.core)]]
    adj = dict(
        zip(
            inputs,
            grad(
                (energy, first),
                inputs,
                grad_outputs=(torch.ones_like(energy), seed),
                retain_graph=True,
            ),
            strict=True,
        )
    )
    targets, weights = [], []
    for lr in j.layers:
        targets.extend((lr.m, lr.rho))
        weights.extend(adj[t][j.dst].detach().requires_grad_() for t in (lr.total, lr.d))
    (dr,) = grad((*targets, pair), j.r, grad_outputs=(*weights, adj[pair]), create_graph=True)
    stock.check(dr, adj[j.r])
    j.forces = (
        (stock.aggregate(dr.detach(), j.dst, j.n) - stock.aggregate(dr.detach(), j.src, j.n))
        .cpu()
        .numpy()
    )
    # Each bond is independent at fixed previous state and adjoint.
    op = stock.ordinary  # TorchScript backward on CUDA has no vmap support.
    left, right = j.layers
    left.J, left.D, right.J, right.D, j.K, right.B = op(dr, (*weights, j.r, right.x))
    stock.check(j.K, j.K.mT)
    for lr in j.layers:
        local_hessian(lr, adj)


class Shared:
    @torch.enable_grad()
    def __init__(self, backend, crystal, types, support):
        b = backend.model
        if (
            backend.name != "mace"
            or backend.sha256 != OMAT_MEDIUM
            or backend.depth != 2
            or len(b.readouts) != 2
            or stock._name(b.readouts[0]) != "LinearReadoutBlock"
            or not hasattr(b, "pair_repulsion")
            or not backend._intact()
        ):
            raise ValueError("requires the intact pinned two-stage OMAT model")
        self.model = b
        self.n = n = len(crystal)
        self.device = dev = backend.device
        self.src, self.dst = (
            torch.as_tensor(x, dtype=torch.long, device=dev) for x in (support.src, support.dst)
        )
        self.shift = torch.as_tensor(support.S, dtype=torch.float64, device=dev)
        self.edge = torch.stack((self.src, self.dst))
        self.head_index = backend.head_index
        self.heads = self.src.new_full((n,), self.head_index)
        self.attrs = one_hot(types, len(backend.species)).double()
        x = torch.tensor(crystal.positions, device=dev)
        r = x[self.src] - x[self.dst] - self.shift @ x.new_tensor(crystal.cell)
        self.r = r.requires_grad_()
        lengths = torch.linalg.vector_norm(self.r, dim=1, keepdim=True)
        self.radial, self.cutoff = b.radial_embedding(
            lengths, self.attrs, self.edge, b.atomic_numbers
        )
        self.angular = b.spherical_harmonics(-self.r)
        pair = b.pair_repulsion_fn(lengths, self.attrs, self.edge, b.atomic_numbers)
        l, first, e = layer(self, 0, b.node_embedding(self.attrs))
        old = first.detach().requires_grad_()
        right, y, f = layer(self, 1, old)
        self.layers = [l, right]
        offset = b.atomic_energies_fn(self.attrs)[:, self.head_index]
        energy = (offset + b.scale_shift(pair + e + f, self.heads)).sum()
        self.energy = energy.item()
        derivatives(self, pair, energy, first, old)
        self.r = self.r.detach()
        del self.radial, self.angular, self.cutoff
        self.readout = stock.diagonal_readout(
            b, y.detach().requires_grad_(), self.heads, self.head_index
        )
        stock.check(self.readout, self.readout.mT)


@torch.no_grad()
def images(jet, p, op, tile, return_bytes):
    """OMAT's mixed input is the linearly lifted sender, with source-positive sign."""
    acc = Grid(p, jet.device, return_bytes=return_bytes)
    acc.edges(jet)
    prev = jet.r.new_empty(p.total[1], 3, op.fin)
    skip = []
    for k, lr in enumerate(jet.layers, 1):
        positions = Images(p, k, jet.device, padded=False)
        if k == 2:
            positions.add_mixed(acc.grid, lr.B.contiguous(), prev)
            del lr.B
            bound = op.bind(lr.angular, lr.weights)
        del lr.angular, lr.weights
        for i in range(p.n):
            lo, hi = map(int, p.cuts[k][i : i + 2])
            s = hi - lo
            idx = torch.as_tensor(p.edges[i], device=jet.device)
            col = positions.direct[idx] - lo
            msg = lr.J.new_zeros(s, 3, lr.J.size(-1))
            rho = lr.D.new_zeros(s, 3, 1)
            msg[col] = lr.J[idx]
            rho[col] = lr.D[idx]
            msg[0] = -msg[col].sum(0)
            rho[0] = -rho[col].sum(0)
            if k == 2:
                bound.add(prev, positions.links, msg, first=lo)
            h, A, B = stock.site(
                jet, lr, i, msg.flatten(0, 1), rho.flatten(0, 1), skip[i] if k == 2 else None, None
            )
            del msg, rho
            if k == 1:
                nxt = jet.layers[1]
                prev[lo:hi] = nxt.layer.linear_up(h).view(s, 3, -1)
                skip.append(stock.element(nxt, h, jet.attrs[i]) if nxt.product.use_sc else None)
            else:
                skip[i] = None
            left, right = positions.pairs[:, lo:hi]
            stock.add_triangular(acc, left, right, A, B, tile, 1)
            del A, B, h
        jet.layers[k - 1] = None
        del lr, positions
    del prev, bound
    return acc.finish()
