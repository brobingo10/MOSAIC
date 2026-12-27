"""Invariant row programs using the release modules and conventions.

Only the energy formulas live here. Orbit logic and differentiation do not
know which program produced a scalar field.
"""

import numpy as np
import torch

from mosaic._field_programs import _angle, _update
from mosaic._portable_bonds import _BondEnergy


def schnet(t, backend):
    A, E = t.atom, t.edge
    types, steps = backend._affine_steps(t.types)
    initial = backend.model.embedding(types).detach()
    d = t.radial()
    h = None
    for step in steps:

        def message(length, *state, step=step):
            neighbor = state[0] if state else initial[t.j[E.rep]]
            weights = step.filters(step.expansion(length[:, 0]))
            return (
                step.sender(neighbor)
                * weights
                * (0.5 * (torch.cos(length * torch.pi / step.cutoff) + 1.0))
            )

        def finish(total, *previous, step=step):
            old = previous[0] if previous else initial[A.rep]
            return step.finish(types[A.rep], step.receiver(total), old)

        send = [] if h is None else [h.take(t.j, t.t)]
        m = t.apply(E, message, d.take(), *send, reduce=(A, t.i))
        h = t.apply(A, finish, m.take(), *([] if h is None else [h.take()]))
    return h


def mattersim(t, backend):
    A, E, P = t.atom, t.edge, t.angle
    net = backend.model
    cutoff = backend.angle_cutoff
    d = t.radial()
    radial = t.apply(E, lambda x: net.rbf(x[:, 0]), d.take())
    initial = net.atom_embedding(
        torch.nn.functional.one_hot(t.types, net.max_z + 1).double()
    ).detach()
    edge = t.apply(E, net.edge_encoder, radial.take())
    sums = []
    if P is not None:

        def theta(u, v):
            cos = (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1))
            return torch.acos(torch.clamp(cos, -1.0 + 1e-7, 1.0 - 1e-7))[:, None]

        def window(r):
            x = r / cutoff
            return torch.clamp(1.0 - 6.0 * x**5 + 15.0 * x**4 - 10.0 * x**3, min=0.0)

        def basis(r, s, angle):
            return net.sbf(s[:, 0], angle[:, 0]) * window(r) * window(s)

        angle = t.geometry(P, theta, t.a, t.b)
        # The native spherical basis contains a TorchScript function. Ordinary
        # three-coordinate probes avoid a compiled CUDA backward over vmap.
        sums = [
            t.apply(
                P,
                basis,
                d.take(t.a),
                d.take(t.b),
                angle.take(),
                reduce=(E, t.a),
                serial=t.types.is_cuda and t.reuse,
            ).take()
        ]
    h = None
    for layer in net.graph_conv.children():
        nodes = [] if h is None else [h.take(t.i), h.take(t.j, t.t)]

        def endpoints(args, nodes=nodes):
            return args[:2] if nodes else (initial[t.i[E.rep]], initial[t.j[E.rep]])

        def change(old, rad, *args, layer=layer, endpoints=endpoints):
            x, y = endpoints(args)
            gate = layer.three_body
            w = gate.atom_mlp(x)
            update = w * args[-1] if sums else torch.zeros_like(w)
            base = old + gate.edge_gate_mlp(update)
            return base + layer.gated_mlp_edge(torch.cat((x, y, base), 1)) * layer.edge_layer_edge(
                rad
            )

        def send(b, rad, *args, layer=layer, endpoints=endpoints):
            x, y = endpoints(args)
            return layer.gated_mlp_atom(torch.cat((x, y, b), 1)) * layer.edge_layer_atom(rad)

        edge = t.apply(E, change, edge.take(), radial.take(), *nodes, *sums)
        m = t.apply(E, send, edge.take(), radial.take(), *nodes, reduce=(A, t.i))
        h = t.apply(
            A, lambda v, old=initial[A.rep]: old + v, m.take(), *([] if h is None else [h.take()])
        )
    return t.apply(
        A, lambda x: net.normalizer(net.final(x).flatten(), t.types[A.rep])[:, None], h.take()
    )


def chgnet(t, backend):
    # Represent an undirected bond at BOTH endpoints. Sum the two oppositely
    # rooted angle contributions once into each copy, translated by t_e.
    net = _BondEnergy(backend.model)
    A, E, P = t.atom, t.edge, t.angle
    initial = net.atom_embedding(t.types - 1).detach()
    length = t.radial()
    bond = t.apply(E, lambda r: net.bond_embedding(net.atom_basis(r[:, 0])), length.take())
    weight = t.apply(E, lambda r: net.atom_weights(net.atom_basis(r[:, 0])), length.take())
    layers = list(net.layers.children())
    active = [k for k, v in enumerate(layers) if P is not None and v.bond is not None]
    if active:
        lookup = {(i, j, *r): k for k, (i, j, r) in enumerate(zip(t.i, t.j, t.t, strict=True))}
        rev = np.array([lookup[(j, i, *-r)] for i, j, r in zip(t.i, t.j, t.t, strict=True)])

        def cosine(u, v):
            return ((u / u.norm(dim=1, keepdim=True)) * (v / v.norm(dim=1, keepdim=True))).sum(
                1, keepdim=True
            )

        def embedding(c):
            phase = torch.acos(c * (1.0 - 1.0e-6)) * net.orders
            basis = torch.cat((phase.new_full((len(c), 1), 2**-0.5), phase.sin(), phase.cos()), 1)
            return net.angle_embedding(basis / torch.pi**0.5)

        angle = t.apply(P, embedding, t.geometry(P, cosine, t.a, t.b).take())
        pair = t.apply(E, lambda r: net.bond_weights(net.bond_basis(r[:, 0])), length.take())
    h = None
    for k, layer in enumerate(layers):

        def msg(b, w, *args, layer=layer):
            x, y = args if args else (initial[t.i[E.rep]], initial[t.j[E.rep]])
            return layer.atom.message(torch.cat((x, b, y), 1)) * w

        args = [] if h is None else [h.take(t.i), h.take(t.j, t.t)]
        total = t.apply(E, msg, bond.take(), weight.take(), *args, reduce=(A, t.i))
        h = t.apply(
            A,
            lambda m, old=initial[A.rep], layer=layer: _update(layer.atom, m, old),
            total.take(),
            *([] if h is None else [h.take()]),
        )
        if k not in active:
            continue

        def message(a, b, s, x, v, w, layer=layer):
            return layer.bond.message(torch.cat((a, b, s, x), 1)) * v * w

        half = t.apply(
            P,
            message,
            bond.take(t.a),
            bond.take(t.b),
            angle.take(),
            h.take(t.i[t.a]),
            pair.take(t.a),
            pair.take(t.b),
            reduce=(E, t.a),
        )
        bond = t.apply(
            E,
            lambda a, b, old, layer=layer: _update(layer.bond, a + b, old),
            half.take(),
            half.take(rev, t.t),
            bond.take(),
        )
        if layer.angle is not None and k < active[-1]:
            angle = t.apply(
                P,
                lambda *x, layer=layer: _angle(layer.angle, *x),
                h.take(t.i[t.a]),
                bond.take(t.a),
                bond.take(t.b),
                angle.take(),
            )

    def readout(x):
        e = net.readout(net.norm(x))
        return e if net.offsets is None else e + net.offsets[t.types[A.rep] - 1, None]

    return t.apply(A, readout, h.take())


PROGRAMS = {"schnet": schnet, "mattersim": mattersim, "chgnet": chgnet}


@torch.enable_grad()
def invariant_response(net, c, meta, tape):
    e = PROGRAMS[net.field_program](tape, net)
    return tape.run(c, e, meta)
