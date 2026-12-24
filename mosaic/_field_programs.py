"""Periodic local field programs and the optional model-provided interface."""

import numpy as np
import torch

from ._bonds import _angles, _pair_edges
from ._fields import Fields


def _update(block, messages, old):
    new = block.project(messages)
    return block.norm(new + old if block.skip else new)


def _angle(block, atom, left, right, old):
    a = block.twoBody_bond(torch.cat((left, right, old, atom), 1))
    if block.resnet:
        a = a + old
    return a if block.angle_norm is None else block.angle_norm(a)


@torch.enable_grad()
def bond_response(crystal, plan, numbers, net, cutoff, meta, *, tile, batch):
    """Anchor bonds in the cell of their representative direction's center."""
    device = numbers.device
    tape = Fields(plan, device)
    i, j, shifts = plan.dst, plan.src, -plan.S
    vectors = crystal.positions[j] - crystal.positions[i] + shifts @ crystal.cell
    links = np.stack((i, j))
    first, inverse = _pair_edges(links, shifts)
    a, b = _angles(links, np.linalg.norm(vectors, axis=1) < cutoff)
    forward = np.arange(len(i)) == first[inverse]
    offset = tape.shifts(shifts)
    # Input bond (center -> neighbor) lives at the neighbor when reversed.
    anchor = np.where(forward, 0, offset)
    L, R = inverse[a], inverse[b]
    dr = torch.as_tensor(vectors[first], device=device)
    x = tape.displacements
    r = tape.apply(lambda u, v: dr + (v - u), x.rows(i[first]), x.rows(j[first], offset[first]))
    bonds = tape.apply(lambda v: net.bond_embedding(net.atom_basis(v.norm(dim=1))), r.rows())
    layers = list(net.layers.children())
    angle_ops = [k for k, layer in enumerate(layers) if len(a) and layer.bond is not None]
    if angle_ops:
        sign = torch.as_tensor(np.where(forward[a] == forward[b], 1.0, -1.0), device=device)

        def embed(left, right):
            u = left / left.norm(dim=1, keepdim=True)
            v = right / right.norm(dim=1, keepdim=True)
            cos = sign * (u * v).sum(1) * (1.0 - 1.0e-6)
            phase = torch.acos(cos)[:, None] * net.orders
            basis = torch.cat((phase.new_full((len(a), 1), 2**-0.5), phase.sin(), phase.cos()), 1)
            return net.angle_embedding(basis / (torch.pi**0.5))

        angles = tape.apply(embed, r.rows(L, anchor[a]), r.rows(R, anchor[b]))

    initial = net.atom_embedding(numbers - 1).detach()
    h = None
    for k, layer in enumerate(layers):
        atom_block = layer.atom
        old = [] if h is None else [h.rows(i), h.rows(j, offset)]

        def atom_msg(bond, vec, *hidden, atom_block=atom_block):
            center, neighbor = hidden if hidden else (initial[i], initial[j])
            features = torch.cat((center, bond, neighbor), 1)
            weight = net.atom_weights(net.atom_basis(vec.norm(dim=1)))
            return atom_block.message(features) * weight

        total = tape.apply(
            atom_msg,
            bonds.rows(inverse, anchor),
            r.rows(inverse, anchor),
            *old,
            reduce=(i, plan.n),
        )
        h = tape.apply(
            lambda m, state=initial, block=atom_block: _update(block, m, state),
            total.rows(),
            *([] if h is None else [h.rows()]),
        )
        if k not in angle_ops:
            continue
        bond_block = layer.bond

        def bond_msg(left, right, angle, center, v, w, bond_block=bond_block):
            features = torch.cat((left, right, angle, center), 1)
            first_weight = net.bond_weights(net.bond_basis(v.norm(dim=1)))
            second_weight = net.bond_weights(net.bond_basis(w.norm(dim=1)))
            return bond_block.message(features) * first_weight * second_weight

        # Each line-graph message is expressed in the output bond frame.
        ca = -anchor[a]
        cb = ca + anchor[b]
        total = tape.apply(
            bond_msg,
            bonds.rows(L),
            bonds.rows(R, cb),
            angles.rows(shift=ca),
            h.rows(i[a], ca),
            r.rows(L),
            r.rows(R, cb),
            reduce=(L, len(first)),
        )
        bonds = tape.apply(
            lambda m, old, block=bond_block: _update(block, m, old), total.rows(), bonds.rows()
        )
        if layer.angle is not None and k < angle_ops[-1]:
            angles = tape.apply(
                lambda *args, layer=layer: _angle(layer.angle, *args),
                h.rows(i[a]),
                bonds.rows(L, anchor[a]),
                bonds.rows(R, anchor[b]),
                angles.rows(),
            )

    def readout(state):
        e = net.readout(net.norm(state))
        return e if net.offsets is None else e + net.offsets[numbers - 1, None]

    energy = tape.apply(readout, h.rows())
    return tape.run(crystal, energy, meta, tile=tile, batch=batch)


def _schnet(tape, net, types, steps):
    """Each continuous filter produces an independent message per edge."""
    initial = net.embedding(types).detach()
    state = None
    for step in steps:

        def message(r, *features, step=step):
            neighbor = features[0] if features else initial[tape.neighbor]
            length = r.norm(dim=1)
            cutoff = 0.5 * (torch.cos(length * torch.pi / step.cutoff) + 1.0)
            weight = step.filters(step.expansion(length)) * cutoff[:, None]
            return step.sender(neighbor) * weight

        def update(total, old=initial, step=step):
            return step.finish(types, step.receiver(total), old)

        inputs = [] if state is None else [tape.neighbors(state)]
        total = tape.aggregate(message, tape.vectors.rows(), *inputs)
        previous = [] if state is None else [state.rows()]
        state = tape.apply(update, total.rows(), *previous)
    return state


def _mattersim(tape, net, cutoff):
    """One directed edge field per block. Group three-body terms at their first leg."""
    r = tape.vectors
    lengths = r.value.detach().norm(dim=1).cpu().numpy()
    a, b = _angles(np.stack((tape.center, tape.neighbor)), lengths < cutoff)
    radial = tape.apply(lambda v: net.rbf(v.norm(dim=1)), r.rows())
    initial = net.atom_embedding(
        torch.nn.functional.one_hot(tape.numbers, net.max_z + 1).double()
    ).detach()
    edge = tape.apply(net.edge_encoder, radial.rows())
    if len(a):

        def window(d):
            t = d / cutoff
            return torch.clamp(1 - 6 * t**5 + 15 * t**4 - 10 * t**3, min=0.0)[:, None]

        def geometry(u, v):
            d, e = u.norm(dim=1), v.norm(dim=1)
            cosine = (u * v).sum(1) / (d * e)
            theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
            return net.sbf(e, theta) * window(d) * window(e)

        sums = tape.apply(geometry, r.rows(a), r.rows(b), reduce=(a, len(lengths)))
    h = None
    layers = list(net.graph_conv.children())
    for k, layer in enumerate(layers):
        atoms = [] if h is None else [tape.centers(h), tape.neighbors(h)]
        triples = [sums.rows()] if len(a) else []

        def update_edge(old, basis, *features, atoms=atoms, triples=triples, layer=layer):
            center, neighbor = (
                features[:2] if atoms else (initial[tape.center], initial[tape.neighbor])
            )
            # The atom-dependent gate is indexed by the common center, so
            # it is constant over the sum of all second legs of (i,j,k).
            term = layer.three_body
            weight = term.atom_mlp(center)
            weighted = weight * features[-1] if triples else torch.zeros_like(weight)
            base = old + term.edge_gate_mlp(weighted)
            z = torch.cat((center, neighbor, base), 1)
            return base + layer.gated_mlp_edge(z) * layer.edge_layer_edge(basis)

        def update_atom(bond, basis, *features, layer=layer):
            center, neighbor = (
                features if features else (initial[tape.center], initial[tape.neighbor])
            )
            z = torch.cat((center, neighbor, bond), 1)
            return layer.gated_mlp_atom(z) * layer.edge_layer_atom(basis)

        if k + 1 == len(layers):
            # The final edge state has only one consumer, on the same
            # directed bond. Differentiate the composition as a single row.
            num_atom_inputs = len(atoms)

            def final(old, basis, *features, bond=update_edge, atom=update_atom, n=num_atom_inputs):
                return atom(bond(old, basis, *features), basis, *features[:n])

            message = tape.aggregate(final, edge.rows(), radial.rows(), *atoms, *triples)
        else:
            edge = tape.apply(update_edge, edge.rows(), radial.rows(), *atoms, *triples)
            message = tape.aggregate(update_atom, edge.rows(), radial.rows(), *atoms)
        h = tape.apply(
            lambda msg, old=initial: old + msg, message.rows(), *([] if h is None else [h.rows()])
        )

    def readout(features):
        return net.normalizer(net.final(features).flatten(), tape.numbers)[:, None]

    return tape.apply(readout, h.rows())


@torch.enable_grad()
def field_response(backend, crystal, support, types, meta):
    program = backend.field_program
    opts = {"tile": backend.tile, "batch": meta["feature_batch"]}
    net = backend.model
    if program == "chgnet":
        if backend.name == "chgnet":
            from ._portable_bonds import _BondEnergy

            net = _BondEnergy(net)
        return bond_response(crystal, support, types, net, backend.angle_cutoff, meta, **opts)
    tape = Fields.from_crystal(crystal, support, types)
    if program == "schnet":
        energy = _schnet(tape, net, *backend._affine_steps(types))
    elif program == "mattersim":
        energy = _mattersim(tape, net, backend.angle_cutoff)
    elif program == "custom":
        energy = net.mosaic_fields(tape)
    else:
        raise ValueError("unknown field program")
    return tape.run(crystal, energy, meta, **opts)
