"""Exact FP64 bond response for local polynomial MACE networks."""

import math
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import one_hot

from ._tace.angular import channel_back
from ._tace.lifted import Accumulator, add_triangular
from .ifc import IFCs


def select_product(backend, support):
    """Report the eligible layout or the reason to use the generic receiver."""
    if backend.product_layout == "portable":
        reason = polynomial_limit(portable_view(backend))
        if not backend._intact():
            reason = "modified or instrumented model"
        if any(len(edges) == 0 for edges in support.edges):
            reason = "empty receiver neighborhood"
        if reason is None:
            return "product", "portable MACE products"
    else:
        reason = ineligible(backend, support)
        if reason is None:
            return "omat", "two-stage density MACE product layout"
        if backend.engine in ("auto", "product"):
            reason = polynomial_limit(backend, support)
            if reason is None:
                return "product", "local polynomial products"
    return None, reason


def ineligible(net, support):
    """Select the fallback before differentiation. Never retry a failed fast build."""
    m = net.model
    if (
        len(net.heads) != 1
        or net.head_index != 0
        or net.head != net.heads[0]
        or net.depth != 2
        or net.cutoff != float(m.r_max)
        or len(m.products) != 2
        or [type(layer).__name__ for layer in m.interactions]
        != ["RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock"]
        or [type(layer).__name__ for layer in m.readouts]
        != ["LinearReadoutBlock", "NonLinearReadoutBlock"]
        or not hasattr(m, "pair_repulsion")
        or _name(getattr(m, "pair_repulsion_fn", None)) != "ZBLBasis"
        or _name(getattr(m, "scale_shift", None)) != "ScaleShiftBlock"
        or m.products[0].use_sc
        or not m.products[1].use_sc
    ):
        return "requires a single-head, two-stage density MACE layout with ZBL"
    reason = polynomial_limit(net, support)
    if reason:
        return reason
    if support is None and not net._intact():
        return "modified or instrumented model"
    for layer, product in zip(m.interactions, m.products, strict=True):
        if (
            _name(getattr(layer, "density_fn", None)) != "FullyConnectedNet"
            or _name(layer.conv_tp) != "TensorProduct"
            or _name(layer.reshape) != "reshape_irreps"
            or getattr(product, "use_agnostic_product", False)
            or layer.skip_tp.irreps_in2.dim != len(net.species)
        ):
            return "requires elemental products and native density maps"
    return None


def _contraction_limit(layer, product, elements):
    """Check the flattened channel and magnetic axes used by Factored."""
    output = product.linear.irreps_in
    contractions = product.symmetric_contractions.contractions
    if len(output) != len(contractions) or not len(output):
        return "expected one contraction per output sector"
    if _name(layer) == _GATED:
        features = layer.linear_2.irreps_out
    elif "Residual" in _name(layer):
        features = layer.linear.irreps_out
    else:
        features = layer.skip_tp.irreps_out
    channels = output[0][0]
    width = sum(ir.dim for _, ir in features)
    if any(c != channels for c, _ in features):
        return "nonuniform MACE product channels"
    species = 1 if getattr(product, "use_agnostic_product", False) else elements
    for op, (count, target) in zip(contractions, output, strict=True):
        if count != channels:
            return "nonuniform MACE output channels"
        out = () if target.dim == 1 else (target.dim,)
        weights = [*reversed(_weights(op)), op.weights_max]
        for degree, weight in enumerate(weights, 1):
            coupling = op.U_tensors(degree)
            if coupling.shape[:-1] != out + (width,) * degree or weight.shape != (
                species,
                coupling.shape[-1],
                channels,
            ):
                return "incompatible fitted MACE contraction or coupling shape"
    return None


def _name(layer):
    return (
        layer.original_name if isinstance(layer, torch.jit.ScriptModule) else type(layer).__name__
    )


def _weights(op):
    if isinstance(op, torch.jit.ScriptModule):
        return list(op.weights.parameters())
    return list(op.weights)


_GATED = "RealAgnosticResidualNonLinearInteractionBlock"


def polynomial_limit(net, support=None):
    """Admit only the native algebra implemented here, independently of the file name."""
    if getattr(net, "_operator_limit", None):
        return net._operator_limit
    if torch.__version__.split("+")[0] != "2.10.0":
        return "unqualified PyTorch version"
    m = net.model
    if support is not None:
        if not net._intact():
            return "modified or instrumented model"
        if any(len(edges) == 0 for edges in support.edges):
            return "empty receiver neighborhood"
    if not hasattr(m, "scale_shift") or not (
        all(_name(a) == "LinearReadoutBlock" for a in m.readouts[:-1])
        and _name(m.readouts[-1]) == "NonLinearReadoutBlock"
    ):
        return "unsupported MACE readout"
    for layer, product in zip(m.interactions, m.products, strict=True):
        if _name(layer) == _GATED:
            if _name(layer.equivariant_nonlin) not in ("Gate", "GatedEquivariantBlock"):
                return "unsupported MACE gate"
            maps = (layer.linear_1, layer.linear_2, layer.linear_res, layer.skip_tp)
        elif _name(layer) in (
            "RealAgnosticInteractionBlock",
            "RealAgnosticResidualInteractionBlock",
            "RealAgnosticDensityInteractionBlock",
            "RealAgnosticDensityResidualInteractionBlock",
        ):
            maps = (layer.linear,)
            try:
                ElementLinear(layer.skip_tp)
            except ValueError as e:
                return str(e)
        else:
            return "messages are not linear in sender features"
        if any(
            _name(a) != "Linear" or getattr(a, "bias_numel", 0)
            for a in (layer.linear_up, product.linear, *maps)
        ):
            return "unsupported MACE linear map or bias"
        product_op = product.symmetric_contractions
        if _name(product_op) != "SymmetricContraction" or any(
            _name(op) != "Contraction"
            or op.correlation not in (2, 3)
            or len(_weights(op)) != op.correlation - 1
            for op in product_op.contractions.children()
        ):
            return "requires quadratic or cubic symmetric contractions"
        if not isinstance(layer, torch.jit.ScriptModule):
            reason = _contraction_limit(layer, product, len(net.species))
            if reason:
                return reason
    return None


def portable_view(backend):
    """Read the original submodules from a MOSAIC receiver program, without e3nn."""
    program = backend.model
    steps = list(program.steps.children())
    if _name(program) != "Program" or not all(_name(s) == "_MaceStep" for s in steps):
        raise ValueError("expected a portable MACE receiver program")
    first, last = steps[0], steps[-1]
    species = {int(z): i for i, z in enumerate(first.elements.tolist())}
    if (
        species.keys() != backend.species.keys()
        or program.lookup[list(species)].tolist() != list(species.values())
        or any(s.head != first.head for s in steps)
    ):
        raise ValueError("inconsistent MACE receiver type lookup or head")
    model = SimpleNamespace(
        atomic_numbers=first.elements,
        node_embedding=program.embedding.embed,
        radial_embedding=first.radial,
        spherical_harmonics=first.angular,
        interactions=[s.interaction for s in steps],
        products=[s.product for s in steps],
        readouts=[s.readout for s in steps if s.readout is not None],
        atomic_energies_fn=last.baseline,
        scale_shift=last.scale,
    )
    if first.pair is not None:
        model.pair_repulsion = True
        model.pair_repulsion_fn = first.pair
    return SimpleNamespace(
        model=model,
        head_index=first.head,
        depth=backend.depth,
        species=species,
        device=backend.device,
        tile=backend.tile,
    )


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
        # TorchScript serializes irreps and instructions as plain tuples.
        # Both forms use the same contiguous, instruction-major weight layout.
        self.paths = []
        self.widths = [mul * (2 * ir[0] + 1) for mul, ir in tp.irreps_out]
        if not tp.shared_weights or not tp.internal_weights or len(tp.irreps_in2) != 1:
            raise ValueError("unexpected elemental map")
        ends = np.cumsum([0] + [mul * (2 * ir[0] + 1) for mul, ir in tp.irreps_in1])
        pos = 0
        for left, right, out, mode, weighted, norm, shape in tp.instructions:
            mi, first = tp.irreps_in1[left]
            mj, second = tp.irreps_in2[right]
            mo, result = tp.irreps_out[out]
            if (
                mode != "uvw"
                or not weighted
                or first != result
                or second[0] != 0
                or second[1] != 1
                or tuple(shape) != (mi, mj, mo)
            ):
                raise ValueError("unsupported path in elemental map")
            end = pos + mi * mj * mo
            weight = tp.weight.detach().flatten()[pos:end].view(mi, mj, mo)
            pos = end
            scale = norm / math.sqrt(2 * result[0] + 1)
            sl = slice(int(ends[left]), int(ends[left + 1]))
            self.paths.append((sl, mi, out, weight.transpose(0, 1), scale))
        if pos != tp.weight.numel():
            raise ValueError("unexpected elemental weight order")

    def __call__(self, x, attrs):
        kind = species_indices(attrs)
        out = [None] * len(self.widths)
        for sl, width, oi, w, scale in self.paths:
            h = x[:, sl].reshape(len(x), width, -1).transpose(1, 2)
            values = torch.bmm(h, w[kind] * scale).transpose(1, 2).flatten(1)
            out[oi] = values if out[oi] is None else values + out[oi]
        return self._combine(x, out)

    def _combine(self, x, out):
        # A scalar first-layer input cannot reach a vector skip output.
        # e3nn writes exact zeros for irreps without an incoming path.
        values = [
            t if t is not None else x.new_zeros(len(x), width)
            for t, width in zip(out, self.widths, strict=True)
        ]
        return torch.cat(values, dim=1)


class Factored:
    """Contract the last angular argument before expanding cubic coefficients.

    The operator U3 is first symmetrized. Store only (i,j) with i<=j for its
    two remaining slots and restore both orientations before the Hessian VJP.
    Work and storage are linear in the number of independent sites.
    """

    def __init__(self, op):
        weights = _weights(op)
        if op.correlation not in (2, 3) or len(weights) != op.correlation - 1:
            raise ValueError("expected quadratic or cubic polynomial")
        self.w1, self.w2, *self.high = [*reversed(weights), op.weights_max]
        self.out = None
        self.op = op

    @torch.no_grad()
    def setup(self, x):
        d = x.size(-1)
        u, v = [symmetric(self.op.U_tensors(k), k, d) for k in (1, 2)]
        self.out = len(u)
        i, j = torch.triu_indices(d, d, device=x.device)
        tri = torch.empty(d, d, dtype=torch.long, device=x.device)
        tri[i, j] = tri[j, i] = torch.arange(len(i), device=x.device)
        self.index = tri.flatten()
        self.u = u.reshape(-1, u.size(-1)).T.contiguous()
        self.v = v[:, i, j].reshape(-1, v.size(-1)).T.contiguous()
        if self.high:
            w = symmetric(self.op.U_tensors(3), 3, d)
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
        cubic = (b * weights(self.high[0])[:, None]).flatten(1) @ self.w if self.high else 0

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


def geometry(obj, v):
    """Native edge inputs, optionally shared by the two density interactions."""
    model = obj.model
    r = v.detach().requires_grad_()
    lengths = torch.linalg.vector_norm(r, dim=1, keepdim=True)
    radial, cutoff = model.radial_embedding(lengths, obj.attrs, obj.edge, model.atomic_numbers)
    angular = model.spherical_harmonics(-r)
    return r, lengths, radial, cutoff, angular


def polynomial(product, features, attrs, factor):
    """Value on a first-order tape, with per-channel second derivatives held aside."""
    n, channels, width = features.shape
    species = attrs.new_ones(n, 1) if getattr(product, "use_agnostic_product", False) else attrs
    values, operators = [], []
    for op in product.symmetric_contractions.contractions.children():
        base, jac, half = factor(op).coefficients(features, species)
        delta = (features - features.detach()).reshape(-1, width, 1)
        values.append((base + torch.bmm(jac, delta)).reshape(n, -1))
        operators.append(
            (jac.reshape(n, channels, -1, width), half.reshape(n, channels, -1, width, width))
        )
    return torch.cat(values, dim=1), operators


def forward(obj, k, h, v, *, shared=None, elemental=ElementLinear):
    model, attrs, n = obj.model, obj.attrs, obj.n
    layer, product = model.interactions[k], model.products[k]
    r, lengths, radial, cutoff, angular = geometry(obj, v) if shared is None else shared
    gated = _name(layer) == _GATED
    if gated:
        # Both embeddings depend on species only. At fixed species this is
        # still a geometry-dependent linear map on the sender features.
        source = layer.source_embedding(attrs)[obj.src]
        target = layer.target_embedding(attrs)[obj.dst]
        radial = torch.cat((radial, source, target), 1)
    w = layer.conv_tp_weights(radial)
    density = hasattr(layer, "density_fn")
    rho = torch.tanh(layer.density_fn(radial) ** 2) if density else lengths * 0
    if cutoff is not None:
        w = w * cutoff
        rho = rho * cutoff
    up = layer.linear_up(h)
    x = up[obj.src]
    m = layer.conv_tp(x, angular, w)
    total = aggregate(m, obj.dst, n)
    residual = "Residual" in _name(layer)
    gate_input = gate_value = None
    if gated:
        d = layer.alpha + layer.beta * aggregate(rho, obj.dst, n)
        rho = rho * layer.beta
        z = layer.linear_1(total) / d
        gate_input = z + layer.linear_res(up)
        gate_value = layer.equivariant_nonlin(gate_input)
        a = layer.linear_2(gate_value)
        gate_input = gate_input.detach()
        skip = None
    else:
        d = (1 if density else layer.avg_num_neighbors) + aggregate(rho, obj.dst, n)
        z = layer.linear(total) / d
        skip = elemental(layer.skip_tp)
        a = z if residual else skip(z, attrs)
    features = layer.reshape(a)
    channels, width = features.shape[-2:]
    core, operators = polynomial(product, features, attrs, Factored)
    y = product.linear(core)
    if residual and product.use_sc:
        y = y + (layer.skip_tp(h) if gated else skip(h, attrs))
    pair = None
    if not k and hasattr(model, "pair_repulsion"):
        pair = model.pair_repulsion_fn(lengths, attrs, obj.edge, model.atomic_numbers)
    part = 0
    if len(model.readouts) > 1 or k + 1 == len(model.interactions):
        readout = model.readouts[k if len(model.readouts) > 1 else 0]
        part = readout(y, obj.heads)[:, obj.head_index]
    lr = SimpleNamespace(
        layer=layer,
        product=product,
        residual=residual,
        skip=skip,
        gate_input=gate_input,
        gate_value=gate_value,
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
        weights=w.detach() if shared is None else w,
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


def diagonal_readout(model, h, heads, index=0):
    """Use the diagonal curvature between two fixed scalar linear maps."""
    readout = model.readouts[-1]
    z = readout.linear_1(h)
    activation = readout.non_linearity(z)
    if getattr(readout, "num_heads", 1) > 1:
        mask = one_hot(heads, readout.num_heads).to(activation.dtype)
        activation = activation * mask.repeat_interleave(activation.size(1) // readout.num_heads, 1)
    output = readout.linear_2(activation)[:, index]
    e = model.scale_shift(output, heads)
    (dz,) = torch.autograd.grad(e.sum(), z, create_graph=True)
    (curvature,) = torch.autograd.grad(dz.sum(), z)
    eye = torch.eye(h.size(1), dtype=h.dtype, device=h.device)
    basis = readout.linear_1(eye) - readout.linear_1(eye.new_zeros(1, h.size(1)))
    matrix = (basis[None] * curvature[:, None, :]) @ basis.T
    # An independent nonconstant direction checks the native normalization
    # and the hypothesized diagonal activation on this actual state.
    e_ref = model.scale_shift(readout(h, heads)[:, index], heads)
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
    local_hessian(lr, grads)


def local_hessian(lr, grads):
    """Finish the polynomial and density response at fixed receiver adjoints."""
    lr.az = grads[lr.z].detach()
    if lr.gate_value is not None:
        lr.gate_adjoint = grads[lr.gate_value].detach()
    del lr.gate_value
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
    def __init__(
        self, backend, crystal, types, support, *, cuda, split=None, elemental=ElementLinear
    ):
        model = self.model = backend.model
        src, dst, shift = support.src, support.dst, support.S
        self.n = n = len(crystal)
        self.device = dev = backend.device
        self.src, self.dst = (torch.as_tensor(x, dtype=torch.long, device=dev) for x in (src, dst))
        self.shift = torch.as_tensor(shift, dtype=torch.float64, device=dev)
        self.edge = torch.stack((self.src, self.dst))
        self.head_index = backend.head_index
        self.heads = self.src.new_full((n,), self.head_index)
        self.attrs = one_hot(types, len(backend.species)).double()
        x = torch.tensor(crystal.positions, device=dev)
        self.r = x[self.src] - x[self.dst] - self.shift @ x.new_tensor(crystal.cell)
        h = model.node_embedding(self.attrs)
        shared = geometry(self, self.r) if split is not None else None
        self.layers = []
        total = 0
        for k in range(backend.depth):
            lr, h, e = forward(self, k, h, self.r, shared=shared, elemental=elemental)
            self.layers.append(lr)
            if lr.pair is not None:
                total = total + lr.pair
            total = total + e
        offsets = model.atomic_energies_fn(self.attrs)[:, self.head_index]
        energy = (offsets + model.scale_shift(total, self.heads)).sum()
        self.energy = energy.item()
        if shared is None:
            variables = [lr.r for lr in self.layers]
        else:
            variables = [shared[0], shared[-1], *(lr.weights for lr in self.layers)]
        for lr in self.layers:
            variables.extend([lr.total, lr.d, lr.z, lr.core])
            if lr.gate_value is not None:
                variables.append(lr.gate_value)
            if lr.pair is not None:
                variables.append(lr.pair)
        raw = torch.autograd.grad(energy, variables, retain_graph=True)
        grads = dict(zip(variables, raw, strict=True))
        g = sum(raw[: backend.depth]) if shared is None else raw[0]
        self.forces = (aggregate(g, self.dst, n) - aggregate(g, self.src, n)).cpu().numpy()
        if shared is None:
            for lr in self.layers:
                edge_partials(lr, grads, self.dst, cuda)
            self.K = sum(lr.K for lr in self.layers)
        else:
            self.K = split(self.layers, grads, self.dst, shared[-1])
        # Readout acts independently at each site. Its input is the last state.
        h = h.detach().requires_grad_()
        if cuda:
            self.readout = diagonal_readout(model, h, self.heads, self.head_index)
        else:
            e = model.scale_shift(model.readouts[-1](h, self.heads)[:, self.head_index], self.heads)
            (dh,) = torch.autograd.grad(e.sum(), h, create_graph=True)
            self.readout = grouped_grad(dh, (h,))[0]
        check(self.readout, self.readout.transpose(-1, -2))


def element(lr, x, attrs):
    """Apply a single receiver's fixed-species linear map to many tangents."""
    return by_kind(lr.skip, x, int(attrs.argmax()))


def by_kind(skip, x, kind):
    out = [None] * len(skip.widths)
    for sl, width, oi, w, scale in skip.paths:
        t = x[:, sl].reshape(len(x), width, -1).transpose(1, 2)
        result = (t.reshape(-1, width) @ (w[kind] * scale)).view(len(x), -1, w.shape[-1])
        y = result.transpose(1, 2).flatten(1)
        out[oi] = y if out[oi] is None else out[oi] + y
    return skip._combine(x, out)


@torch.enable_grad()
def gate_products(lr, i, dt):
    """Compute the weighted gate Hessian and the gate Jacobian along dt.

    Each row is an independent tangent of the same receiver. Differentiating
    the input gradient with respect to its output seed also gives the JVP.
    """
    t = lr.gate_input[i].expand(len(dt), -1).contiguous().requires_grad_()
    seed = lr.gate_adjoint[i].expand(len(dt), -1).contiguous().requires_grad_()
    value = lr.layer.equivariant_nonlin(t)
    (g,) = torch.autograd.grad(value, t, seed, create_graph=True)
    return torch.autograd.grad(g, (t, seed), dt)


def site(jet, lr, i, delta, density, skip, previous):
    """Map aggregated incoming messages to tangents and ordered Gram factors."""
    d = lr.d[i]
    linear = lr.layer.linear_1 if lr.gate_input is not None else lr.layer.linear
    dz = (linear(delta) - density * lr.z[i]) / d
    a = [density / d]
    b = [-2 * (lr.az[i] * dz).sum(1, keepdim=True)]
    if lr.gate_input is not None:
        dt = dz
        if previous is not None:
            dt[: len(previous)] += lr.layer.linear_res(previous)
        hv, dy = gate_products(lr, i, dt)
        a.append(dt)
        b.append(hv)
        f = lr.layer.reshape(lr.layer.linear_2(dy))
    else:
        f = lr.layer.reshape(dz if lr.residual else element(lr, dz, jet.attrs[i]))
    a.append(f.flatten(1))
    b.append(torch.bmm(f.transpose(0, 1), lr.hess[i]).transpose(0, 1).flatten(1))
    parts = [
        torch.bmm(f.transpose(0, 1), j[i].transpose(1, 2)).transpose(0, 1).flatten(1)
        for j in lr.jac
    ]
    h = lr.product.linear(torch.cat(parts, dim=1))
    if skip is not None:
        h[: len(skip)] += skip
    if lr.k + 1 == len(jet.layers):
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


def _channel_layout(lr):
    tp = lr.layer.conv_tp
    if isinstance(tp, torch.jit.ScriptModule):
        return False
    c, u = lr.channels, sum(ir.dim for _, ir in tp.irreps_in1)
    return not (
        u > c
        or any(m != c for irs in (tp.irreps_in1, tp.irreps_out) for m, _ in irs)
        or len(tp.instructions) != len(tp.irreps_out)
        or any(
            path.connection_mode != "uvu" or path.i_out != k or not path.has_weight
            for k, path in enumerate(tp.instructions)
        )
    )


def angular_map(lr, edge):
    """Evaluate directions once on the actual bonds and assemble a linear map."""
    tp = lr.layer.conv_tp
    c, u = lr.channels, sum(ir.dim for _, ir in tp.irreps_in1)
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


def incoming(jet, lr, p, i, previous, acc, msg, rho, batch, grouped):
    """Assemble the actual receiver in its original order, including the central slot."""
    k = lr.k + 1
    edges = p.edges[i]
    c, mapped = p.gather(k, i)
    col = torch.as_tensor(c, dtype=torch.long, device=jet.device)
    index = torch.as_tensor(edges, device=jet.device)
    msg[col] = lr.J[index]
    rho[col] = lr.D[index]
    msg[0] = -msg[col].sum(0)
    rho[0] = -rho[col].sum(0)
    left, right = [torch.as_tensor(v, device=jet.device) for v in p.pairs(k, i)]
    if k > 1:
        transport(lr, p, edges, mapped, previous, acc, left, right, col, msg, batch, grouped)
    return left, right


@torch.no_grad()
def images(jet, p, tile, batch, grouped, *, site_batches=None):
    acc = Accumulator(p, jet.device)
    acc.edges(jet)
    previous, skip = [], []
    for k, lr in enumerate(jet.layers, 1):
        next_state, next_skip = [None] * p.n, [None] * p.n
        schedule = site_batches[k - 1] if site_batches is not None else None
        if schedule is not None:
            from ._accelerate.mace_sites import receivers

            for left, right, a, b in receivers(
                jet, lr, p, previous, skip, next_state, next_skip, acc, batch, schedule
            ):
                add_triangular(acc, left, right, a, b, tile, 1)
        else:
            for i in range(p.n):
                s = p.counts[k][i]
                msg = jet.r.new_zeros((s, 3, lr.J.size(-1)))
                rho = jet.r.new_zeros((s, 3, 1))
                left, right = incoming(jet, lr, p, i, previous, acc, msg, rho, batch, grouped)
                h, a, b = site(
                    jet,
                    lr,
                    i,
                    msg.flatten(0, 1),
                    rho.flatten(0, 1),
                    skip[i] if k > 1 else None,
                    previous[i] if k > 1 else None,
                )
                if k < p.depth:
                    next_lr = jet.layers[k]
                    next_state[i] = next_lr.layer.linear_up(h)
                    if next_lr.residual and next_lr.product.use_sc:
                        next_skip[i] = (
                            next_lr.layer.skip_tp(h)
                            if next_lr.gate_input is not None
                            else element(next_lr, h, jet.attrs[i])
                        )
                add_triangular(acc, left, right, a, b, tile, 1)
        previous, skip = next_state, next_skip
    return acc.finish(quadratic=True)


def build(backend, crystal, support, types, meta, *, split=None, site_batches=None):
    """Build all ordered IFCs on the same support as the ordinary MACE backend."""
    if backend.product_layout == "portable":
        types = backend.model.lookup[types]
        backend = portable_view(backend)
    cuda = backend.device.type == "cuda"
    # CUDA TorchScript cannot batch all second backwards. Use scalar seeds
    # and channelwise angular products. The CPU uses the full readout Hessian.
    batch = 64 if cuda else 128
    elemental = ElementLinear
    if site_batches is not None:
        from ._accelerate.mace_sites import GroupedElement

        elemental = GroupedElement
    jet = MaceJet(backend, crystal, types, support, cuda=cuda, split=split, elemental=elemental)
    grouped = cuda and all(_channel_layout(lr) for lr in jet.layers[1:])
    r, b = images(jet, support, backend.tile, batch, grouped=grouped, site_batches=site_batches)
    meta.update(
        energy_eV=jet.energy,
        plan=support.cost(),
        dtype="float64",
        derivative="independent bond derivatives with product and density curvature",
        mace_engine=meta["engine"],
        angular_images=batch,
        grouped_angular=grouped,
        serial_seeds=cuda,
        diagonal_readout=cuda,
        gated_interactions=sum(lr.gate_input is not None for lr in jet.layers),
    )
    return IFCs(crystal, r, b, meta, jet.forces)
