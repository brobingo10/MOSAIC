"""Two-layer MACE with one shared radial / angular graph.

The receiver state at the layer boundary is split into equal-value leaves.
Its cotangent is reconstructed before collapsing the periodic reverse pass.
The numerical Hessian sees independent sender states at fixed geometry.
"""

import torch
from torch.autograd import grad
from torch.nn.functional import one_hot

from mosaic import _omat as stock

from ._images import Grid, Images


def derivatives(j, pair, energy, first, old):
    # `energy` sees the second-layer input as an independent leaf. The sole
    # severed derivative path is restored with its fixed periodic cotangent.
    (seed,) = grad(energy, old, retain_graph=True)
    inputs = [j.r]
    if pair is not None:
        inputs.append(pair)
    inputs.extend(a for lr in j.layers for a in (lr.total, lr.d, lr.z, lr.core))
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
    dr, weights = stock.message_gradient(j.layers, j.r, j.dst, pair, adj)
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
        lr.weights = lr.weights.detach()
        stock.local_hessian(lr, adj)


class Shared:
    @torch.enable_grad()
    def __init__(self, backend, crystal, types, support):
        b = backend.model
        if backend.name != "mace":
            raise ValueError("expected MACE")
        reason = stock.ineligible(backend, support, cuda_ifc=True)
        if reason:
            raise ValueError(reason)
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
        shared = stock.geometry(self, r)
        self.r = shared[0]
        left, first, e = stock.forward(self, 0, b.node_embedding(self.attrs), r, shared=shared)
        old = first.detach().requires_grad_()
        right, y, f = stock.forward(self, 1, old, r, shared=shared)
        self.layers = [left, right]
        offset = b.atomic_energies_fn(self.attrs)[:, self.head_index]
        total = e + f if left.pair is None else left.pair + e + f
        energy = (offset + stock.scale_energy(b, total, self.heads)).sum()
        self.energy = energy.item()
        derivatives(self, left.pair, energy, first, old)
        self.r = self.r.detach()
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
                skip.append(
                    stock.element(nxt, h, jet.attrs[i])
                    if nxt.residual and nxt.product.use_sc
                    else None
                )
            else:
                skip[i] = None
            left, right = positions.pairs[:, lo:hi]
            stock.add_triangular(acc, left, right, A, B, tile, 1)
            del A, B, h
        jet.layers[k - 1] = None
        del lr, positions
    del prev, bound
    return acc.finish()
