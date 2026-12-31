"""site replay (d0793f1), adapted for the shared geometry derivative, using the frozen periodic VJP from v0.6.1.

The graph of shared edge features is independent of the local adjoint replay.
Site cotangents are acquired through ordinary grad calls. Re-evaluate each
layer's actual ACE basis, without casting or substituting the CG constants.
"""

from types import SimpleNamespace

import torch
from torch.autograd import grad

from mosaic._tace import linearize as lin
from mosaic._tace.linearize import check, require, scatter

from .joint import component_rows, joint_geometry


def local_hessian(g, x):
    return component_rows(g, (x,), retain=False)[0]


def periodic(model, b, atoms):
    net = lin.TaceLayers(model, b, atoms.get_volume())
    rep = net.rep
    require(not hasattr(rep, "final_norm") and len(rep.products) == 5, "unsupported TACE")
    layers = []
    for j, (L, p) in enumerate(zip(rep.interactions, rep.products, strict=True)):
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
        layers.append(SimpleNamespace(layer=L, prod=p, last=j == 4))
    return net, layers


def density_part(L, rho, cut):
    out = torch.tanh(rho**2)
    if cut is not None and L.apply_density_cutoff:
        out = out * cut
    return out


@torch.no_grad()
def constants(net, layers, idx):
    rep = net.rep
    attrs = net.attrs
    r = net.vectors
    length = lin._length(r)
    radial, cut = rep.radial_basis(length, attrs, idx, rep.atomic_numbers, None)
    angle = rep.o3_angular_basis(r / length)
    ef = rep.edge_embedding(net.features[0], attrs, radial, idx, cut)
    for j, lr in enumerate(layers):
        h = net.features[j]
        L = lr.layer
        feat = rep.edge_updates[j](h, attrs, ef, idx, cut)
        lr.X = L.linear_up(h)
        lr.weight = L.edge_info(feat)
        w = lr.weight if cut is None else lr.weight * cut
        lr.angles = angle
        lr.cut = cut
        lr.m = L.linear_down(L.rejector(lr.X, angle, w, idx))
        lr.rho = L.edge_density(feat)
        lr.d = scatter(density_part(L, lr.rho, cut), idx[1], len(attrs)) * L.beta + L.alpha
        require(torch.min(abs(lr.d)).item() > 1e-9, "singular density")


def sites(net, layers, b):
    constants(net, layers, b["edge_index"])
    for j, lr in enumerate(layers):
        p, L = lr.prod, lr.layer
        m = lr.m.detach().requires_grad_()
        d = lr.d.detach().requires_grad_()
        z = m / d
        g = L.nonlinearity(z)
        a = L.linear_nonlinearity(g)
        op = p.aces[0]
        q = op(a, a)
        h = p.linear(p.coefs[0](a, net.attrs) + p.coefs[1](q, net.attrs))
        if hasattr(L, "resnetBB"):
            h = h + L.resnetBB(net.features[j], net.attrs)
        if lr.last:
            r = net.vectors.detach().requires_grad_()
            graph = net.graph._replace(edge_vector=r, edge_length=lin._length(r))
            y = net.net.readout_fn(b, graph, {"descriptors": [h]})["node_energy"]
            check(y, net.node_energy)
        else:
            check(h, net.features[j + 1])
            y = h
        lr.am, lr.ad, lr.az, ag, aq = grad(
            y, (m, d, z, g, q), grad_outputs=net.adjoints[j], retain_graph=lr.last
        )
        lr.z = z.detach()
        check(lr.am, lr.az / lr.d)
        check(lr.ad, -(lr.az * lr.z).sum_to_size(lr.d.size()) / lr.d)
        lr.gate = lin.gate_data(L, lr.z, ag, g.detach())
        lr.ace = lin.ace_data(op, a.detach(), aq, lin.make_cg(op, net.vectors), q.detach())
        if lr.last:
            dh, de = grad(y.sum(), (h, r), create_graph=True)
            lr.readout_K = local_hessian(dh, h)
            lr.repulsive_K = local_hessian(de, r)
            lr.repulsive_grad = de.detach()


def edge_part(net, layers, index, span):
    idx = index[:, span]
    src, dst = idx
    r = net.vectors[span].detach().requires_grad_()
    rep = net.rep
    length = lin._length(r)
    radial, cut = rep.radial_basis(length, net.attrs, idx, rep.atomic_numbers, None)
    ang = rep.o3_angular_basis(r / length)
    # NonLinearEdgeEmbedding ignores node states. Element2EdgeUpdate adds
    # only the two constant elemental embeddings. TaceLayers checks both.
    ef = rep.edge_embedding(net.features[0], net.attrs, radial, idx, cut)
    terms, duals, states, weights = [], [], [], []
    for k, lr in enumerate(layers):
        L = lr.layer
        feat = rep.edge_updates[k](net.features[k], net.attrs, ef, idx, cut)
        w = L.edge_info(feat)
        if cut is not None:
            w = w * cut
        x = lr.X[src].detach().requires_grad_(k > 0)
        if k:
            states.append(x)
        # The affine bias is constant. It is subtracted once at verification
        # before scatter and added once to the receiver's reference value.
        m = L.linear_down(L.rejector.tp(x, ang, w))
        d = density_part(L, L.edge_density(feat), cut) * L.beta
        terms.extend((m, d))
        duals.extend((lr.am[dst].detach().requires_grad_(), lr.ad[dst].detach().requires_grad_()))
        weights.append(w.detach())
    jet = joint_geometry(r, terms, duals, states)
    g, K, jac, B = jet.gradient, jet.curvature, jet.jacobians, jet.mixed
    records = []
    for k, lr in enumerate(layers):
        records.append(
            (
                jac[2 * k],
                jac[2 * k + 1],
                B[k - 1] if k else r.new_empty(len(r), 3, 0),
                terms[2 * k].detach(),
                terms[2 * k + 1].detach(),
                weights[k],
            )
        )
    return g, K, ang.detach(), records


def build(model, atoms, b, *, slab=128):
    jet = SimpleNamespace(one_shot=True)
    require(
        slab > 0
        and model.convention == "native"
        and model.model.get_cutoff() == model.cutoff
        and model.model.get_max_neighbors() == model.max_neighbors,
        "requires native precision, fixed cutoff and neighbor settings",
    )
    net, layers = periodic(model, b, atoms)
    sites(net, layers, b)
    jet.layers = layers
    jet.index = b["edge_index"]
    jet.n = len(atoms)
    jet.src, jet.dst = jet.index
    jet.shift = b["edge_shifts"]
    jet.attrs = net.attrs
    jet.r, jet.device = net.vectors, net.vectors.device
    jet.energy, jet.node_energy = net.energy, net.node_energy
    jet.forces, jet.stress, jet.mass = net.forces, net.stress, atoms.get_masses()
    # Write each completed edge slab once into its final storage. In
    # particular, never retain a list of all five layers' raw messages.
    count = len(jet.src)
    gradient = torch.empty_like(jet.r)
    jet.K = jet.r.new_empty(count, 3, 3)
    for lr in layers:
        lr.m_check = torch.zeros_like(lr.m)
        lr.d_check = torch.zeros_like(lr.d)
        bias = lr.layer.linear_down.bias
        lr.base = lr.m.new_zeros(lr.m.size(1))
        if bias is not None:
            lr.base[: len(bias)] = bias
    for start in range(0, count, slab):
        span = slice(start, min(count, start + slab))
        g, K, ang, records = edge_part(net, layers, jet.index, span)
        if start == 0:
            angle = ang.new_empty(count, ang.size(1))
        gradient[span] = g
        jet.K[span] = K
        angle[span] = ang
        for lr, (J, D, B, em, ed, w) in zip(layers, records, strict=True):
            if not start:
                lr.J, lr.D, lr.B, lr.weights = (
                    v.new_empty((count, *v.shape[1:])) for v in (J, D, B, w)
                )
            lr.J[span], lr.D[span], lr.B[span], lr.weights[span] = J, D, B, w
            lr.m_check.index_add_(0, jet.dst[span], em - lr.base)
            lr.d_check.index_add_(0, jet.dst[span], ed)
        del g, K, ang, records, J, D, B, em, ed, w
    jet.edge_gradient = gradient + layers[-1].repulsive_grad
    jet.K.add_(layers[-1].repulsive_K)
    check(jet.K, jet.K.mT)
    for lr in layers:
        lr.angular = angle
        check(lr.m_check + lr.base, lr.m)
        check(lr.d_check + lr.layer.alpha, lr.d)
        check(lr.weight if lr.cut is None else lr.weight * lr.cut, lr.weights)
        check(lr.angles, lr.angular)
        del (
            lr.rho,
            lr.cut,
            lr.angles,
            lr.weight,
            lr.m,
            lr.am,
            lr.ad,
            lr.m_check,
            lr.d_check,
            lr.base,
            lr.X,
        )
    check(
        scatter(jet.edge_gradient, jet.src, jet.n) - scatter(jet.edge_gradient, jet.dst, jet.n),
        jet.forces,
    )
    check(jet.edge_gradient.T @ jet.r / atoms.get_volume(), jet.stress)
    return jet
