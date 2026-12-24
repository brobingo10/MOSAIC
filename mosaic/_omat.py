"""Exact FP64 bond response for the pinned, two-interaction OMAT default head."""

import math
from itertools import chain, permutations
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import one_hot

from ._tace.angular import channel_back
from ._tace.lifted import Accumulator, add_triangular
from .ifc import IFCs
from .mace import OMAT_MEDIUM


def state_signature(model):
    """Track replacement, hooks and in-place edits of the frozen loaded network.

    The file digest authorizes the initial model. Tensor version counters only
    detect ordinary PyTorch mutations. Callers must keep the backend immutable.
    """
    modules = []
    for module in model.modules():
        if (
            module.training
            or module._forward_hooks
            or module._forward_pre_hooks
            or module._backward_hooks
            or module._backward_pre_hooks
        ):
            return None
        modules.append((type(module), id(module)))
    tensors = []
    for t in chain(model.parameters(), model.buffers()):
        if (
            t.requires_grad
            or t.is_inference()
            or (t.is_floating_point() and t.dtype != torch.float64)
        ):
            return None
        tensors.append((id(t), t.data_ptr(), t._version, t.device, t.dtype, t.size()))
    return modules, tensors


def ineligible(net, support):
    """Select the fallback before differentiation. Never retry a failed fast build."""
    if net.digest_kind != "file" or net.sha256 != OMAT_MEDIUM:
        return "requires the pinned MACE-OMAT-0-medium file"
    if torch.__version__.split("+")[0] != "2.10.0":
        return "unqualified PyTorch version"
    m = net.model
    if (
        net.head != "default"
        or net.heads != ["default"]
        or net.head_index != 0
        or net.depth != 2
        or net.cutoff != 6.0
        or len(m.products) != 2
        or [type(layer).__name__ for layer in m.interactions]
        != ["RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock"]
        or [type(layer).__name__ for layer in m.readouts]
        != ["LinearReadoutBlock", "NonLinearReadoutBlock"]
        or not hasattr(m, "pair_repulsion")
        or not hasattr(m, "scale_shift")
        or m.products[0].use_sc
        or not m.products[1].use_sc
    ):
        return "unsupported head or interaction layout"
    if net._omat_state is None or net._omat_state != state_signature(m):
        return "modified or instrumented model"
    for layer, product in zip(m.interactions, m.products, strict=True):
        if any(
            op.correlation != 3 or len(op.weights) != 2
            for op in product.symmetric_contractions.contractions
        ):
            return "unsupported polynomial layout"
        if any(
            ins.connection_mode != "uvw" or not ins.has_weight for ins in layer.skip_tp.instructions
        ):
            return "unsupported elemental map"
    if any(len(edges) == 0 for edges in support.edges):
        return "empty receiver neighborhood"
    return None


def symmetric(cg, degree, width):
    """Symmetrize only the slots hit by the same x. Keep every checkpoint coefficient."""
    cg = cg.reshape(-1, *([width] * degree), cg.shape[-1])
    perms = tuple(permutations(range(1, degree + 1)))
    sym = cg.clone()
    for p in perms[1:]:
        sym += cg.permute(0, *p, degree + 1)
    sym /= len(perms)
    return sym.contiguous()


def species_indices(y):
    """Discrete, fixed elemental input for the benchmark checkpoint."""
    if y.ndim != 2 or y.requires_grad or y.dtype != torch.float64:
        raise ValueError("expected frozen elemental attributes")
    kind = y.argmax(1)
    if not torch.equal(torch.nn.functional.one_hot(kind, y.shape[-1]).double(), y):
        raise ValueError("requires exact one-hot element vectors")
    return kind


class ElementLinear:
    """Scalar second input of the e3nn uvw TP is a constant one-hot vector.

    For each allowed path the angular part is I / sqrt(2l+1). Keep the
    checkpoint path weights including their normalization. No regeneration
    of a checkpoint tensor or parameter differentiation.
    """

    def __init__(self, tp):
        self.paths = []
        self.nout = len(tp.irreps_out)
        if not tp.shared_weights or not tp.internal_weights or len(tp.irreps_in2) != 1:
            raise ValueError("unexpected elemental map")
        for k, ins in enumerate(tp.instructions):
            first = tp.irreps_in1[ins.i_in1]
            second = tp.irreps_in2[ins.i_in2]
            out = tp.irreps_out[ins.i_out]
            if (
                ins.connection_mode != "uvw"
                or not ins.has_weight
                or first.ir != out.ir
                or second.ir.l != 0
                or second.ir.p != 1
            ):
                raise ValueError("unsupported path in elemental map")
            weight = tp.weight_view_for_instruction(k).detach()
            if weight.shape != (first.mul, second.mul, out.mul):
                raise ValueError("unexpected weight order")
            scale = ins.path_weight / math.sqrt(out.ir.dim)
            self.paths.append(
                (
                    tp.irreps_in1.slices()[ins.i_in1],
                    first.mul,
                    ins.i_out,
                    weight.transpose(0, 1),
                    scale,
                )
            )

    def __call__(self, x, attrs):
        kind = species_indices(attrs)
        out = [None] * self.nout
        for sl, width, oi, w, scale in self.paths:
            h = x[:, sl].reshape(len(x), width, -1).transpose(1, 2)
            values = torch.bmm(h, w[kind] * scale).transpose(1, 2).flatten(1)
            out[oi] = values if out[oi] is None else values + out[oi]
        return torch.cat(out, dim=1)


class Factored:
    """Contract the last angular argument before expanding cubic coefficients.

    The operator U3 is first symmetrized. Store only (i,j) with i<=j for its
    two remaining slots and restore both orientations before the Hessian VJP.
    Work and storage are linear in the number of independent sites.
    """

    def __init__(self, op):
        if op.correlation != 3 or len(op.weights) != 2:
            raise ValueError("expected exactly three polynomial degrees")
        self.w1, self.w2 = reversed(list(op.weights))
        self.w3 = op.weights_max
        self.out = None
        self.op = op

    @torch.no_grad()
    def setup(self, x):
        d = x.size(-1)
        u, v, w = [symmetric(self.op.U_tensors(k), k, d) for k in (1, 2, 3)]
        self.out = len(u)
        i, j = torch.triu_indices(d, d, device=x.device)
        tri = torch.empty(d, d, dtype=torch.long, device=x.device)
        tri[i, j] = tri[j, i] = torch.arange(len(i), device=x.device)
        self.index = tri.flatten()
        self.u = u.reshape(-1, u.size(-1)).T.contiguous()
        self.v = v[:, i, j].reshape(-1, v.size(-1)).T.contiguous()
        self.w = w[:, i, j].reshape(-1, d * w.size(-1)).T.contiguous()

    @torch.no_grad()
    def coefficients(self, x, y):
        k = species_indices(y)
        if self.out is None:
            self.setup(x)
        n, c, d = x.shape

        def weights(w):
            return w[k].transpose(1, 2).reshape(n * c, -1)

        b = x.detach().reshape(n * c, d, 1)
        linear = (weights(self.w1) @ self.u).view(n * c, self.out, d)
        quad = weights(self.w2) @ self.v
        cubic = (b * weights(self.w3)[:, None]).flatten(1) @ self.w

        def restore(x):
            return (
                x.view(n * c, self.out, -1).index_select(2, self.index).view(n * c, self.out * d, d)
            )

        half = restore(quad + 3 * cubic)
        deriv = linear + torch.bmm(restore(2 * quad + 3 * cubic), b).view_as(linear)
        val = torch.bmm(linear + torch.bmm(restore(quad + cubic), b).view_as(linear), b)
        return val, deriv, half


def grouped_grad(g, variables):
    """One batch of components, summing over independent edges or readouts."""
    seed = torch.eye(g.size(1), dtype=g.dtype, device=g.device)
    parts = torch.autograd.grad(g.sum(0), variables, grad_outputs=seed, is_grads_batched=True)
    return [part.transpose(0, 1).contiguous() for part in parts]


def check(x, y):
    if not torch.allclose(x, y, rtol=0, atol=1e-9):
        raise ArithmeticError("inconsistent OMAT local derivatives")


def aggregate(message, dst, n):
    return message.new_zeros(n, message.shape[-1]).index_add_(0, dst, message)


def forward(obj, k, h, v):
    model, attrs, n = obj.model, obj.attrs, obj.n
    layer, product = model.interactions[k], model.products[k]
    r = v.detach().requires_grad_()
    lengths = torch.linalg.vector_norm(r, dim=1, keepdim=True)
    radial, cutoff = model.radial_embedding(lengths, attrs, obj.edge, model.atomic_numbers)
    angular = model.spherical_harmonics(-r)
    w = layer.conv_tp_weights(radial)
    rho = torch.tanh(layer.density_fn(radial) ** 2)
    if cutoff is not None:
        w = w * cutoff
        rho = rho * cutoff
    x = layer.linear_up(h)[obj.src]
    m = layer.conv_tp(x, angular, w)
    total = aggregate(m, obj.dst, n)
    d = 1 + aggregate(rho, obj.dst, n)
    z = layer.linear(total) / d
    skip = ElementLinear(layer.skip_tp)
    a = z if k else skip(z, attrs)
    features = layer.reshape(a)
    channels, width = features.shape[-2:]
    values, operators = [], []
    for op in product.symmetric_contractions.contractions:
        base, jac, half = Factored(op).coefficients(features, attrs)
        delta = (features - features.detach()).reshape(-1, width, 1)
        # First derivative graph only. The analytic second derivative is used below.
        values.append((base + torch.bmm(jac, delta)).view(n, -1))
        operators.append(
            (jac.view(n, channels, -1, width), half.view(n, channels, -1, width, width))
        )
    core = torch.cat(values, dim=1)
    y = product.linear(core)
    if k:
        y = y + skip(h, attrs)
    pair = None if k else model.pair_repulsion_fn(lengths, attrs, obj.edge, model.atomic_numbers)
    part = model.readouts[k](y, obj.heads)[:, 0]
    lr = SimpleNamespace(
        layer=layer,
        product=product,
        skip=skip,
        r=r,
        x=x,
        m=m,
        rho=rho,
        pair=pair,
        z=z,
        d=d,
        total=total,
        ops=operators,
        core=core,
        k=k,
        angular=angular.detach(),
        weights=w.detach(),
        channels=channels,
        width=width,
    )
    return lr, y, part


def ordinary(g, variables):
    """Independent scalar seeds for CUDA TorchScript graphs without vmap support."""
    reduced = g.sum(0)
    results = [
        torch.autograd.grad(value, variables, retain_graph=j + 1 < len(reduced))
        for j, value in enumerate(reduced.unbind())
    ]
    return [torch.stack(parts, 1) for parts in zip(*results, strict=True)]


def diagonal_readout(model, h, heads):
    """Use the diagonal curvature between two fixed scalar linear maps."""
    readout = model.readouts[1]
    if getattr(readout, "num_heads", 1) != 1:
        raise ValueError("single head required")
    z = readout.linear_1(h)
    output = readout.linear_2(readout.non_linearity(z))[:, 0]
    e = model.scale_shift(output, heads)
    (dz,) = torch.autograd.grad(e.sum(), z, create_graph=True)
    (curvature,) = torch.autograd.grad(dz.sum(), z)
    eye = torch.eye(h.size(1), dtype=h.dtype, device=h.device)
    basis = readout.linear_1(eye) - readout.linear_1(eye.new_zeros(1, h.size(1)))
    matrix = (basis[None] * curvature[:, None, :]) @ basis.T
    # An independent nonconstant direction checks the native normalization
    # and the hypothesized diagonal activation on this actual state.
    e_ref = model.scale_shift(readout(h, heads)[:, 0], heads)
    (dh,) = torch.autograd.grad(e_ref.sum(), h, create_graph=True)
    v = torch.arange(h.numel(), dtype=h.dtype, device=h.device).sin().view_as(h)
    (hv,) = torch.autograd.grad(dh, h, grad_outputs=v)
    check(dh, dz @ basis.T)
    check(hv, torch.bmm(matrix, v.unsqueeze(2)).squeeze(2))
    return matrix


def edge_partials(lr, grads, idx, serial):
    """Each edge sees its own independent copy of the receiver adjoint."""

    def leaf(x):
        return grads[x][idx].detach().requires_grad_()

    a, d = leaf(lr.total), leaf(lr.d)
    targets, duals = (lr.m, lr.rho), (a, d)
    if lr.pair is not None:
        targets += (lr.pair,)
        duals += (grads[lr.pair],)
    (dr,) = torch.autograd.grad(targets, lr.r, grad_outputs=duals, create_graph=True)
    check(dr, grads[lr.r])
    inputs = (a, d, lr.r, lr.x) if lr.k else (a, d, lr.r)
    lr.J, lr.D, lr.K, *mixed = (ordinary if serial else grouped_grad)(dr, inputs)
    lr.B = mixed[0] if mixed else None
    check(lr.K, lr.K.transpose(-1, -2))
    lr.az = grads[lr.z].detach()
    lr.z, lr.d = lr.z.detach(), lr.d.detach()
    hess = []
    shift = 0
    for jac, half in lr.ops:
        f = lr.channels * jac.shape[2]
        adj = grads[lr.core][:, shift : shift + f].reshape(*jac.shape[:-1])
        hess.append(2 * (adj[:, :, :, None, None] * half).sum(2))
        shift += f
    if shift != lr.core.shape[1]:
        raise ValueError("wrong angular layout")
    lr.hess = sum(hess)
    check(lr.hess, lr.hess.transpose(-1, -2))
    lr.jac = [j for j, _ in lr.ops]
    del lr.ops, lr.r, lr.x, lr.pair, lr.m, lr.rho, lr.core, lr.total


class MaceJet:
    @torch.enable_grad()
    def __init__(self, backend, crystal, types, support, *, cuda):
        model = self.model = backend.model
        src, dst, shift = support.src, support.dst, support.S
        self.n = n = len(crystal)
        self.device = dev = backend.device
        self.src, self.dst = (torch.as_tensor(x, dtype=torch.long, device=dev) for x in (src, dst))
        self.shift = torch.as_tensor(shift, dtype=torch.float64, device=dev)
        self.edge = torch.stack((self.src, self.dst))
        self.heads = self.src.new_zeros(n)
        self.attrs = one_hot(types, len(backend.species)).double()
        x = torch.tensor(crystal.positions, device=dev)
        self.r = x[self.src] - x[self.dst] - self.shift @ x.new_tensor(crystal.cell)
        h = model.node_embedding(self.attrs)
        one, h, e1 = forward(self, 0, h, self.r)
        two, h, e2 = forward(self, 1, h, self.r)
        self.layers = (one, two)
        energy = model.atomic_energies_fn(self.attrs)[:, 0]
        energy = (energy + model.scale_shift(one.pair + e1 + e2, self.heads)).sum()
        self.energy = energy.item()
        variables = [lr.r for lr in self.layers]
        for lr in self.layers:
            variables.extend([lr.total, lr.d, lr.z, lr.core])
        variables.append(one.pair)
        raw = torch.autograd.grad(energy, variables, retain_graph=True)
        grads = dict(zip(variables, raw, strict=True))
        g = raw[0] + raw[1]
        self.forces = (aggregate(g, self.dst, n) - aggregate(g, self.src, n)).cpu().numpy()
        for lr in self.layers:
            edge_partials(lr, grads, self.dst, cuda)
        self.K = one.K + two.K
        # Readout acts independently at each site. Its input is the last state.
        h = h.detach().requires_grad_()
        if cuda:
            self.readout = diagonal_readout(model, h, self.heads)
        else:
            e = model.scale_shift(model.readouts[1](h, self.heads)[:, 0], self.heads)
            (dh,) = torch.autograd.grad(e.sum(), h, create_graph=True)
            self.readout = grouped_grad(dh, (h,))[0]
        check(self.readout, self.readout.transpose(-1, -2))


def element(lr, x, attrs):
    """Apply a single receiver's fixed-species linear map to many tangents."""
    kind = int(attrs.argmax())
    out = [None] * lr.skip.nout
    for sl, width, oi, w, scale in lr.skip.paths:
        t = x[:, sl].reshape(len(x), width, -1).transpose(1, 2)
        result = (t.reshape(-1, width) @ (w[kind] * scale)).view(len(x), -1, w.shape[-1])
        y = result.transpose(1, 2).flatten(1)
        out[oi] = y if out[oi] is None else out[oi] + y
    return torch.cat(out, 1)


def site(jet, lr, i, delta, density, skip):
    """Map aggregated incoming messages to tangents and ordered Gram factors."""
    d = lr.d[i]
    dz = (lr.layer.linear(delta) - density * lr.z[i]) / d
    a = [density / d]
    b = [-2 * (lr.az[i] * dz).sum(1, keepdim=True)]
    f = lr.layer.reshape(dz if lr.k else element(lr, dz, jet.attrs[i]))
    a.append(f.flatten(1))
    b.append(torch.bmm(f.transpose(0, 1), lr.hess[i]).transpose(0, 1).flatten(1))
    parts = [
        torch.bmm(f.transpose(0, 1), j[i].transpose(1, 2)).transpose(0, 1).flatten(1)
        for j in lr.jac
    ]
    h = lr.product.linear(torch.cat(parts, dim=1))
    if lr.k:
        h[: len(skip)] += skip
        a.append(h)
        b.append(h @ jet.readout[i])
    return h, torch.cat(a, 1), torch.cat(b, 1)


def channels(x, irreps, c):
    return torch.cat(
        [
            x[..., s].reshape(*x.shape[:-1], c, ir.dim)
            for s, (_, ir) in zip(irreps.slices(), irreps, strict=True)
        ],
        -1,
    )


def angular_map(lr, edge):
    """Evaluate directions once on the actual bonds and assemble a linear map."""
    tp = lr.layer.conv_tp
    c, u = lr.channels, sum(ir.dim for _, ir in tp.irreps_in1)
    if (
        u > c
        or any(m != c for irs in (tp.irreps_in1, tp.irreps_out) for m, _ in irs)
        or len(tp.instructions) != len(tp.irreps_out)
        or any(
            path.connection_mode != "uvu" or path.i_out != k or not path.has_weight
            for k, path in enumerate(tp.instructions)
        )
    ):
        raise ValueError("unsupported channel coupling")
    unit = torch.eye(c, u, dtype=lr.J.dtype, device=lr.J.device)[None]
    x = channel_back(unit, tp.irreps_in1)
    weights = lr.weights[edge]
    basis = tp(x.expand(len(edge), -1), lr.angular[edge], torch.ones_like(weights))
    K = channels(basis, tp.irreps_out, c)[:, :u]
    dims = [ir.dim for _, ir in tp.irreps_out]
    w = weights.view(len(edge), -1, c).transpose(1, 2)
    A = torch.cat(
        [
            mat[:, None] * wt[:, :, None, None]
            for mat, wt in zip(K.split(dims, dim=-1), w.unbind(-1), strict=True)
        ],
        -1,
    )
    return A.permute(1, 0, 2, 3).reshape(c, -1, sum(dims))


def angles(lr, edge, idx, slots, rows, msg, batch):
    """Contract the independent multiplicity channels across all incoming bonds."""
    tp = lr.layer.conv_tp
    A = angular_map(lr, edge)
    c, eu, _ = A.shape
    # Index the transpose of the previous-to-current map, separately per edge.
    m = rows.size(1) // 3
    inverse = idx.new_full((len(edge), len(msg)), m)
    seq = torch.arange(m, device=msg.device)
    for r, t in enumerate(slots):
        length = len(t) // 3
        inverse[r, idx[r, :length]] = seq[:length]
    data = torch.nn.functional.pad(channels(rows, tp.irreps_in1, c), (0, 0, 0, 0, 0, 3))
    data = data.unflatten(1, (m + 1, 3))
    ids = torch.arange(len(edge), device=msg.device)[:, None]
    for lo in range(0, len(msg), batch):
        section = slice(lo, lo + batch)
        sub = data[ids, inverse[:, section]]
        b = sub.permute(3, 1, 2, 0, 4).reshape(c, -1, eu)
        d = torch.bmm(b, A).transpose(0, 1)
        msg[section] += channel_back(d, tp.irreps_out).view(-1, 3, msg.size(-1))


def transport(lr, p, edges, mapped, prev, acc, left, right, col, msg, batch, grouped):
    """Only angular paths present in the incoming support are propagated.

    The linear sender variation uses the same primitive angular and radial
    tensors as the primal. Scatter each mixed term into both bond endpoints.
    """
    dev = msg.device
    if not len(edges):
        return
    slots = [prev[p.src[e]] for e in edges]
    rows = torch.nn.utils.rnn.pad_sequence(slots, batch_first=True)
    m = rows.size(1) // 3
    mapping = np.zeros((len(edges), m), dtype=np.int64)
    for r, t in enumerate(mapped):
        mapping[r, : len(t)] = t
    idx = torch.as_tensor(mapping, device=dev)
    edge = torch.as_tensor(edges, device=dev)
    mat = torch.bmm(lr.B[edge], rows.transpose(1, 2))
    cart = mat.view(len(edges), 3, m, 3).transpose(1, 2).reshape(-1, 9)
    for target, scale in ((left[col], 2.0), (left[:1], -2.0)):
        ix = target[:, None] + right[idx]
        acc.grid.index_add_(0, ix.flatten(), cart, alpha=scale)
    if grouped:
        return angles(lr, edge, idx, slots, rows, msg, batch)
    x = rows.flatten(0, 1)
    send = edge.repeat_interleave(3 * m)
    receive = idx.flatten()
    for lo in range(0, len(receive), batch):
        here = slice(lo, lo + batch)
        loc = slice(3 * lo, 3 * (lo + batch))
        e = send[loc]
        z = lr.layer.conv_tp(x[loc], lr.angular[e], lr.weights[e])
        msg.index_add_(0, receive[here], z.view(-1, 3, z.size(1)))


@torch.no_grad()
def images(jet, p, tile, batch, grouped):
    acc = Accumulator(p, jet.device)
    acc.edges(jet)
    previous, skip = [], []
    for k, lr in enumerate(jet.layers, 1):
        for i in range(p.n):
            s = p.counts[k][i]
            edges = p.edges[i]
            c, mapped = p.gather(k, i)
            col = torch.as_tensor(c, dtype=torch.long, device=jet.device)
            index = torch.as_tensor(edges, device=jet.device)
            msg = jet.r.new_zeros((s, 3, lr.J.size(-1)))
            rho = jet.r.new_zeros((s, 3, 1))
            msg[col] = lr.J[index]
            rho[col] = lr.D[index]
            msg[0] = -msg[col].sum(0)
            rho[0] = -rho[col].sum(0)
            left, right = [torch.as_tensor(v, device=jet.device) for v in p.pairs(k, i)]
            if k == 2:
                transport(
                    lr, p, edges, mapped, previous, acc, left, right, col, msg, batch, grouped
                )
            h, a, b = site(
                jet, lr, i, msg.flatten(0, 1), rho.flatten(0, 1), skip[i] if k == 2 else None
            )
            if k == 1:
                next_lr = jet.layers[1]
                previous.append(next_lr.layer.linear_up(h))
                skip.append(element(next_lr, h, jet.attrs[i]))
            add_triangular(acc, left, right, a, b, tile, 1)
    return acc.finish(quadratic=True)


def build(backend, crystal, support, types, meta):
    """Build all ordered IFCs on the same support as the ordinary MACE backend."""
    cuda = backend.device.type == "cuda"
    # CUDA TorchScript cannot batch all second backwards. Use scalar seeds
    # and channelwise angular products. The CPU uses the full readout Hessian.
    batch = 64 if cuda else 128
    jet = MaceJet(backend, crystal, types, support, cuda=cuda)
    r, b = images(jet, support, backend.tile, batch, grouped=cuda)
    meta.update(
        energy_eV=jet.energy,
        plan=support.cost(),
        dtype="float64",
        derivative="independent bond derivatives with product and density curvature",
        mace_engine="omat",
        angular_images=batch,
        grouped_angular=cuda,
        serial_seeds=cuda,
        diagonal_readout=cuda,
    )
    return IFCs(crystal, r, b, meta, jet.forces)
