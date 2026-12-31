"""Second variation of a 5-layer TACE graph, at one geometry.

There is no Taylor step size. We cache q-independent partial derivatives.
Only tangent features, edge displacements and quadratic forms need visiting
again. Every force/second-order input refers to an individual edge image.
"""

from types import SimpleNamespace

import torch

from .periodic import TaceLayers, _length


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(a, b, tol=2.0e-9):
    torch.testing.assert_close(a, b, rtol=0, atol=tol)


def scatter(x, idx, n):
    return x.new_zeros(n, *x.shape[1:]).index_add_(0, idx, x)


def local_hessian(grad, x):
    # Independent rows, e.g. each readout or each repulsive pair term.
    return torch.stack(
        [torch.autograd.grad(g.sum(), x, retain_graph=True)[0] for g in grad.unbind(1)], 1
    )


def pair_jets(net, j, idx, src, dst, X, am, ad, r0):
    """One m and density contribution per edge, independent sender variables.
    Backpropagating against am,ad produces mixed/geometry Hessians, while
    differentiation vs the dual variables yields all geometry Jacobians.
    """
    rep = net.rep
    layer = rep.interactions[j]
    r = r0.detach().requires_grad_(True)
    x = X[src].detach().requires_grad_(True)
    a = am[dst].detach().requires_grad_(True)
    d = ad[dst].detach().requires_grad_(True)
    length = _length(r)
    radial, cutoff = rep.radial_basis(length, net.attrs, idx, rep.atomic_numbers, None)
    ang = rep.o3_angular_basis(r / length)
    h = net.features[j]
    ef = rep.edge_embedding(h, net.attrs, radial, idx, cutoff)
    feat = rep.edge_updates[j](h, net.attrs, ef, idx, cutoff)
    w = layer.edge_info(feat)
    if cutoff is not None:
        w = w * cutoff
    m = layer.linear_down(layer.rejector.tp(x, ang, w))
    b = layer.linear_down.bias
    if b is not None:
        m = torch.cat((m[:, : len(b)] - b, m[:, len(b) :]), dim=1)
    dens = torch.tanh(layer.edge_density(feat) ** 2) * layer.beta
    if cutoff is not None and layer.apply_density_cutoff:
        dens = dens * cutoff
    (dr,) = torch.autograd.grad((m, dens), r, grad_outputs=(a, d), create_graph=True)
    pieces = [
        torch.autograd.grad(v.sum(), (a, d, r, x), retain_graph=i < 2)
        for i, v in enumerate(dr.unbind(1))
    ]
    J, D, K, B = (torch.stack(t, 1).contiguous() for t in zip(*pieces))
    return (J, D, K, B, m.detach(), dens.detach(), dr.detach(), w.detach(), ang.detach())


def gate_data(layer, z, lam, actual):
    gate = layer.nonlinearity
    with torch.no_grad():
        perm = gate.sc(torch.arange(z.size(1), device=z.device, dtype=z.dtype)[None])
        a, b = [v[0].long() for v in perm]
        expand = torch.repeat_interleave(
            torch.arange(len(a), device=a.device),
            torch.tensor(
                [ir.dim for mul, ir in gate.irreps_gated for _ in range(mul)], device=a.device
            ),
        )
    # All activations are scalar per gate. Use the model's actual constants.
    x = z[:, a].detach().requires_grad_()
    act = gate.act_gates(x)
    (gp,) = torch.autograd.grad(act.sum(), x, create_graph=True)
    (gpp,) = torch.autograd.grad(gp.sum(), x)
    y = z[:, b]
    G = act.detach()[:, expand]
    H = gp.detach()[:, expand]
    check(G * y, actual)
    # dg=G*dy+H*y*dx, second variation times lambda
    # = 2*lambda*H*dy*dx + lambda*y*G''*dx^2.
    return (a[expand], b, G, H * y, lam * H, lam * y * gpp[:, expand])


def make_cg(op, like):
    # One channel suffices, since 'uuu' products do not mix channels.
    # Use the actual loaded TP, including any originally rounded constants.
    n = 36
    require(all(a[3] == "uuu" and not a[4] for a in op.instructions), "unsupported TP")
    # Seed all channels in parallel for pairs of basis vectors.
    i = torch.arange(n * n, device=like.device)
    pad = torch.nn.functional.pad(i, (0, (-len(i)) % 64)).reshape(-1, 64)

    def packed(v):
        return torch.cat(
            [
                torch.nn.functional.one_hot((v - l * l).clamp(0, 2 * l), 2 * l + 1)
                .to(like.dtype)
                .mul(((v >= l * l) & (v < (l + 1) ** 2))[..., None])
                .flatten(1)
                for l in range(6)
            ],
            dim=1,
        )

    out = op(packed(pad // 36), packed(pad % 36))
    c = torch.cat(
        [
            out[:, s].reshape(len(pad), 64, ir.dim)
            for (mul, ir), s in zip(op.irreps_out, op.irreps_out.slices())
        ],
        dim=2,
    )
    return c.reshape(-1, c.shape[-1])[: n * n].reshape(n, n, -1).contiguous()


def channels(x, irreps):
    return torch.cat(
        [x[:, s].reshape(len(x), 64, ir.dim) for (mul, ir), s in zip(irreps, irreps.slices())], 2
    )


def ace_data(op, A, tau, cg, Q):
    a = channels(A, op.irreps_in1)
    lam = channels(tau, op.irreps_out)
    # Channelwise JVP to the *unmixed* ACE product, and curvature wrt A.
    M = cg + cg.transpose(0, 1)
    J = (a @ M.reshape(36, -1)).view(len(A), 64, 36, -1)
    K = (lam @ M.flatten(0, 1).T).view(len(A), 64, 36, 36)
    check((a.unsqueeze(-2) @ J).squeeze(-2) * 0.5, channels(Q, op.irreps_out))
    return J, K


def layer_setup(net, b, j, cg, chunk):
    """Primitive adjoints come from the unmodified periodic computation."""
    rep = net.rep
    L = rep.interactions[j]
    p = rep.products[j]
    require(
        L.resnet_type == "BB"
        and not hasattr(L, "norm1")
        and not hasattr(L, "norm2")
        and L.scatter_norm == "no_cutoff_density"
        and p.correlation == 2
        and not p.use_bilinear_ace
        and type(p.linear_up).__name__ == "Identity"
        and not hasattr(p, "shared_coefs")
        and not p.agnostic,
        "unexpected layer",
    )
    idx = b["edge_index"]
    src, dst = idx
    n = len(net.attrs)
    h = net.features[j].detach().requires_grad_(j > 0)
    attrs = net.attrs
    X = L.linear_up(h)
    r = net.vectors.detach()
    rep = net.rep
    length = _length(r)
    radial, cutoff = rep.radial_basis(length, attrs, idx, rep.atomic_numbers, None)
    ang = rep.o3_angular_basis(r / length)
    ef = rep.edge_embedding(h, attrs, radial, idx, cutoff)
    feat = rep.edge_updates[j](h, attrs, ef, idx, cutoff)
    w = L.edge_info(feat)
    if cutoff is not None:
        w = w * cutoff
    m = L.linear_down(L.rejector(X, ang, w, idx)).detach().requires_grad_()
    density = torch.tanh(L.edge_density(feat) ** 2)
    if cutoff is not None and L.apply_density_cutoff:
        density = density * cutoff
    d = (scatter(density, dst, n) * L.beta + L.alpha).detach().requires_grad_()
    require(torch.min(abs(d)).item() > 1e-9, "singular density")
    z = m / d
    g = L.nonlinearity(z)
    a = L.linear_nonlinearity(g)
    op = p.aces[0]
    q = op(a, a)
    h1 = p.linear(p.coefs[0](a, attrs) + p.coefs[1](q, attrs))
    if hasattr(L, "resnetBB"):
        h1 = h1 + L.resnetBB(h, attrs)
    last = j == 4
    if not last:
        check(h1, net.features[j + 1])
        y = h1
    else:
        require(not hasattr(rep, "final_norm"), "unexpected final normalization")
        r_zbl = net.vectors.detach().requires_grad_()
        graph = net.graph._replace(edge_vector=r_zbl, edge_length=_length(r_zbl))
        y = net.net.readout_fn(b, graph, {"descriptors": [h1]})["node_energy"]
        check(y, net.node_energy)
    adj = net.adjoints[j]
    ds = torch.autograd.grad(y, (m, d, z, g, q), grad_outputs=adj, retain_graph=last)
    am, ad, az, ag, tau = ds
    lr = SimpleNamespace(
        layer=L, prod=p, z=z.detach(), d=d.detach(), az=az, X=X.detach(), last=last
    )
    if last:
        dh, de = torch.autograd.grad(y.sum(), (h1, r_zbl), create_graph=True)
        lr.readout_K = local_hessian(dh, h1)
        lr.repulsive_K = local_hessian(de, r_zbl)
        lr.repulsive_grad = de.detach()
    lr.gate = gate_data(L, lr.z, ag, g.detach())
    lr.ace = ace_data(op, a.detach(), tau, cg, q.detach())
    parts = []
    for k in range(0, len(src), chunk):
        sl = slice(k, k + chunk)
        parts.append(pair_jets(net, j, idx[:, sl], src[sl], dst[sl], lr.X, am, ad, r[sl]))
    lr.J, lr.D, lr.K, lr.B, ep, ed, lr.gr, lr.weights, lr.angular = [
        torch.cat(t, dim=0) for t in zip(*parts)
    ]
    bias = 0 * am
    if L.linear_down.bias is not None:
        bias[:, : len(L.linear_down.bias)] += L.linear_down.bias
    check(scatter(ep, dst, n) + bias, m.detach())
    check(scatter(ed, dst, n) + L.alpha, d.detach())
    check(lr.weights, w)
    check(lr.angular, ang)
    check(lr.K, lr.K.transpose(1, 2))
    return lr


class Jet:
    """Read-only cache of first and (adjoint-contracted) second derivatives."""

    def __init__(self, model, atoms, b, chunk=512):
        require(
            model.model.get_cutoff() == model.cutoff
            and model.model.get_max_neighbors() == model.max_neighbors,
            "fixed cutoff and neighbor settings required",
        )
        net = TaceLayers(model, b, atoms.get_volume())
        self.n = len(atoms)
        self.src, self.dst = b["edge_index"]
        self.index = b["edge_index"]
        self.shift = b["edge_shifts"]
        self.attrs = net.attrs
        self.r = net.vectors
        self.energy = net.energy
        self.node_energy = net.node_energy
        self.forces = net.forces
        self.stress = net.stress
        self.device = self.r.device
        self.mass = atoms.get_masses()
        self.layers = []
        for j in range(5):
            op = net.rep.products[j].aces[0]
            # Inspect each layer's own tensor, including its actual angular buffers.
            lr = layer_setup(net, b, j, make_cg(op, self.r), chunk)
            self.layers.append(lr)
        gr = sum(l.gr for l in self.layers) + lr.repulsive_grad
        self.edge_gradient = gr
        self.K = sum(l.K for l in self.layers) + lr.repulsive_K
        check(scatter(gr, self.src, self.n) - scatter(gr, self.dst, self.n), self.forces)
        check(gr.T @ self.r / atoms.get_volume(), self.stress)


def match_oeq(model):
    """Recreate the FP64 fused interaction's angular coefficients in e3nn.

    TACE builds native tensor-product buffers in FP32 while loading the FP32
    checkpoint. OEQ builds CG coefficients directly in FP64 when configured
    as in 98_publish. Only edge TP constants (never ACE, never learned tensors)
    are refreshed, only on a local in-memory model. Compare vs frozen OEQ.
    """
    import re

    from e3nn.o3 import wigner_3j

    count = 0
    delta = 0.0
    for layer in model.model.readout_fn.representation.interactions:
        for name, tensor in layer.rejector.tp.named_buffers():
            hit = re.search(r"_w3j_(\d+)_(\d+)_(\d+)$", name)
            if hit:
                new = wigner_3j(*map(int, hit.groups()), device=tensor.device, dtype=torch.float64)
                require(
                    tensor.dtype == torch.float64 and new.shape == tensor.shape,
                    "TP coefficient mismatch",
                )
                delta = max(delta, float((tensor - new).abs().max()))
                tensor.copy_(new)
                count += 1
    require(count == 124 and delta < 1e-7, "check installed tensor products")
    return count, delta
