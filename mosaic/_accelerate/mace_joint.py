"""Joint derivative tape of the signed site and edge representatives.

The periodic reverse is weighted by physical multiplicities. Local partials
take one physical copy of the adjoint and hold the hidden sender fixed.
The optional split uses the same per-physical-edge convention for the
shared angular and radial cotangents as for the geometry itself.
"""

from types import SimpleNamespace

import numpy as np
import torch
from torch.autograd import grad

from mosaic import _omat

from . import cpu


def monomials(u, degree):
    """Collect every nonzero of a stored U, including repeated angular indices."""
    a = u.detach().numpy().reshape(-1, *([16] * degree), u.size(-1))
    nz = np.nonzero(a)
    slots = np.sort(np.stack(nz[1:-1]), axis=0)
    key = nz[0]
    for v in slots:
        key = 16 * key + v
    distinct, inverse = np.unique(key, return_inverse=True)
    rule = np.full((len(distinct), 4), -1, np.int64)
    for i in range(degree, 0, -1):
        distinct, rule[:, i] = np.divmod(distinct, 16)
    rule[:, 0] = distinct
    coeff = np.zeros((len(rule), a.shape[-1]))
    np.add.at(coeff, (inverse.reshape(-1), nz[-1]), a[nz])
    return torch.from_numpy(rule), torch.from_numpy(coeff)


class Polynomial:
    """The reduced program groups symmetric slots before applying fitted weights."""

    def __init__(self, op):
        self.op = op

    @staticmethod
    def supports(model):
        """Bound terms and site-output rows for each width-16 ABI packet."""
        for layer, prod in zip(model.interactions, model.products, strict=True):
            if isinstance(layer, torch.jit.ScriptModule):
                return False
            for op in prod.symmetric_contractions.contractions.children():
                if isinstance(op, torch.jit.ScriptModule):
                    return False
                for d in range(1, op.correlation + 1):
                    u = op.U_tensors(d)
                    # At most 16 * (16 + 136 + 816) distinct monomials.
                    if (
                        u.numel() > 1 << 20
                        or not u.numel()
                        or u.shape[-d - 1 : -1] != (16,) * d
                        or not 1 <= u.numel() // (16**d * u.shape[-1]) <= 16
                        or op.weights_max.size(-1) != 128
                    ):
                        return False
        return True

    @torch.no_grad()
    def coefficients(self, x, attrs):
        op = self.op
        outputs = op.U_tensors(1).numel() // (16 * op.U_tensors(1).size(-1))
        weights = (*reversed(_omat._weights(op)), op.weights_max)
        rules, projections = zip(
            *(monomials(op.U_tensors(d), d) for d in range(1, len(weights) + 1)), strict=True
        )
        rules = torch.cat(rules)
        if not len(rules):
            # A zero angular tensor is allowed on the full-list route.
            return _omat.Factored(op).coefficients(x, attrs)
        # The C packet holds 128 sites and 256 site-output rows. Also
        # bound the per-species table of channel weights to 32 MiB.
        packet = min(128, 256 // outputs, (32 << 20) // (len(rules) * 128 * 8))
        # When the final half-Hessian is large, avoid retaining every
        # packet alongside a second complete copy for concatenation.
        result = None
        for start in range(0, len(x), packet):
            v, a = x[start : start + packet], attrs[start : start + packet]
            kinds, which = torch.unique(_omat.species_indices(a), sorted=True, return_inverse=True)
            taps = [
                proj @ w.index_select(0, kinds)
                for proj, w in zip(projections, weights, strict=True)
            ]
            parts = cpu.monomials(
                v.detach().transpose(1, 2).contiguous(),
                torch.cat(taps, 1),
                rules,
                which.reshape(-1),
                outputs,
            )
            if len(x) <= packet:
                return parts
            if result is None:
                result = tuple(x.new_empty(len(x) * 128, *part.shape[1:]) for part in parts)
            for target, part in zip(result, parts, strict=True):
                target[start * 128 : (start + len(v)) * 128].copy_(part)
            del part, parts, taps
        return result


def _repulsion(model, lengths, attrs, s):
    """Temporarily give each directed edge a separate receiving atom."""
    n = len(lengths)
    dst = torch.arange(n, device=lengths.device)
    edge = torch.stack((dst + n, dst))
    doubled = torch.cat((attrs[s.row], attrs[s.col]))
    values = model.pair_repulsion_fn(lengths, doubled, edge, model.atomic_numbers)
    if values.shape != (2 * n,) or torch.any(values[n:] != 0):
        raise ArithmeticError("unexpected pair repulsion convention")
    return values[:n]


def _layer(j, k, h, factor):
    model, s, attrs = j.model, j.layout, j.attrs
    layer, product = model.interactions[k], model.products[k]
    w = layer.conv_tp_weights(j.radial)
    rho = torch.tanh(layer.density_fn(j.radial).square())
    if j.cutoff is not None:
        w = w * j.cutoff
        rho = rho * j.cutoff
    x = s.gather(layer.linear_up(h), k)
    m = layer.conv_tp(x, j.angular, w)
    total = s.sum(m) * s.primal[k]
    d = 1 + s.sum(rho)
    z = layer.linear(total) / d
    skip = _omat.ElementLinear(layer.skip_tp)
    features = layer.reshape(z if k else skip(z, attrs))
    core, ops = _omat.polynomial(product, features, attrs, factor)
    y = product.linear(core)
    if k:
        y = y + skip(h, attrs)
    e = model.readouts[k](y, j.heads)[:, j.head_index]
    lr = SimpleNamespace(
        k=k,
        layer=layer,
        product=product,
        skip=skip,
        residual=bool(k),
        gate_input=None,
        gate_value=None,
        pair=None,
        r=j.r,
        x=x,
        m=m,
        rho=rho,
        z=z,
        d=d,
        total=total,
        ops=ops,
        core=core,
        angular=j.angular.detach(),
        weights=w,
        width=16,
        channels=128,
        B=None,
    )
    return lr, y, e


def _wide(j, pair, adj):
    dr, leaves = _omat.message_gradient(j.layers, j.r, j.layout.row, pair, adj)
    left, right = j.layers
    # CUDA TorchScript double backward requires independent Cartesian seeds.
    differentiate = _omat.ordinary if dr.is_cuda else _omat.grouped_grad
    left.J, left.D, right.J, right.D, K, right.B = differentiate(dr, (*leaves, j.r, right.x))
    _omat.check(K, K.mT)
    for lr in j.layers:
        lr.weights = lr.weights.detach()
        _omat.local_hessian(lr, adj)
    return K


def _derivatives(j, pair, energy, first, old, p, split):
    s = j.layout
    (seed,) = grad(energy, old, retain_graph=True)
    entries = [j.r, pair]
    if split is not None:
        entries.extend([j.angular, *(lr.weights for lr in j.layers)])
    edge_variables = len(entries)
    for lr in j.layers:
        entries.extend((lr.total, lr.d, lr.z, lr.core))
    accumulated = grad((energy, first), entries, (torch.ones_like(energy), seed), retain_graph=True)
    adj = {}
    for k, (t, v) in enumerate(zip(entries, accumulated, strict=True)):
        count = s.edges if k < edge_variables else s.sites
        adj[t] = v / count.reshape(-1, *([1] * (v.ndim - 1)))
    force = adj[j.r][s.owner] * s.q[s.leg]
    src, dst = (torch.as_tensor(a, device=j.device) for a in (p.src, p.dst))
    j.forces = (_omat.aggregate(force, dst, p.n) - _omat.aggregate(force, src, p.n)).cpu().numpy()
    if split is None:
        K = _wide(j, pair, adj)
    else:
        # Exactly one pair term. Split includes both angular/radial mixed
        # orders and the independent sender variation of the second layer.
        j.layers[0].pair = pair
        K = split(j.layers, adj, s.row, j.angular)
    j.K = K * s.edges[:, None, None]
    for lr in j.layers:
        lr.center = -s.sum(lr.J) * s.tangent[lr.k]
        lr.center_d = -s.sum(lr.D) * s.cartesian[:, :, None]
    # Incoming links below refer to the original, full directed edge list.
    right = j.layers[1]
    right.angular = right.angular[s.owner] * s.angular
    right.weights = right.weights[s.owner]


class Joint:
    @torch.enable_grad()
    def __init__(self, net, c, p, s, *, reduce, factor=None, split=None):
        model = self.model = net.model
        self.layout = s
        self.device = dev = net.device
        self.head_index = net.head_index
        self.heads = torch.full((len(s.g.rep),), net.head_index, dtype=torch.long, device=dev)
        types = torch.tensor([net.species[z] for z in c.numbers[s.g.rep]], device=dev)
        self.attrs = torch.nn.functional.one_hot(types, len(net.species)).double()
        self.src, self.dst = (
            torch.as_tensor(t[s.rep], dtype=torch.long, device=dev) for t in (p.src, p.dst)
        )
        self.shift = torch.tensor(p.S[s.rep], dtype=torch.float64, device=dev)
        self.edge = torch.stack((s.col, s.row))
        self.r, lengths, self.radial, self.cutoff, self.angular = _omat.geometry(
            self, s.vectors.to(dev)
        )
        pair = _repulsion(model, lengths, self.attrs, s)
        if factor is None:
            factor = Polynomial if reduce else _omat.Factored
        left, first, e0 = _layer(self, 0, model.node_embedding(self.attrs), factor)
        # Reinsert the periodic boundary seed once. The second derivative
        # with respect to the bond then sees an independent sender argument.
        old = first.detach().requires_grad_()
        right, y, e1 = _layer(self, 1, old, factor)
        self.layers = [left, right]
        zbl = s.sum(pair[:, None]).flatten()
        offsets = model.atomic_energies_fn(self.attrs)[:, self.head_index]
        energy = ((offsets + model.scale_shift(e0 + e1 + zbl, self.heads)) * s.sites).sum()
        self.energy = energy.item()
        _derivatives(self, pair, energy, first, old, p, split)
        self.r = self.r.detach()
        del self.radial, self.angular, self.cutoff
        self.readout = _omat.diagonal_readout(
            model, y.detach().requires_grad_(), self.heads, self.head_index
        )
        _omat.check(self.readout, self.readout.mT)
