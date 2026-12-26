"""Project independent receivers together without merging any image coordinates."""

import numpy as np
import torch

from ._derivatives import check_features, contract_rows, primal
from ._images import ImageAccumulator


def _project(plan, k, group, state, vectors, previous):
    """Each center and each incoming edge has its own private feature slot."""
    device = state.device
    width = max(plan.counts[k][i] for i in group)
    u = state.new_zeros((len(group), width, 3), requires_grad=True)
    sources = np.concatenate([plan.edges[i] for i in group])
    senders = plan.src[sources]
    ids = torch.as_tensor(np.r_[list(group), senders], dtype=torch.long, device=device)
    targets = np.repeat(np.arange(len(group)), [len(plan.edges[i]) for i in group])
    edge = torch.stack(
        (
            torch.as_tensor(targets, device=device),
            torch.arange(len(group), len(ids), device=device),
        )
    )
    addresses = []
    if previous is not None:
        width_in = previous.shape[1] // 3
        lookup = np.zeros((len(ids), width_in), dtype=np.int64)
        for j, i in enumerate(group):
            size = plan.counts[k - 1][i]
            lookup[j, :size] = np.arange(size) + j * width
    offset = 0
    for base, i in enumerate(group):
        cols, mapped = plan.gather(k, i)
        addresses.append(cols + base * width)
        if previous is not None:
            # Slots for the previous image Jacobians are shared by primal
            # species only. Each view receives its own image displacements.
            for j, pos in enumerate(mapped, len(group) + offset):
                lookup[j, : len(pos)] = pos + base * width
        offset += len(cols)
    direct = torch.as_tensor(np.concatenate(addresses), device=device)
    bonds = (
        vectors[torch.as_tensor(sources, device=device)] + u.flatten(0, 1)[direct] - u[edge[0], 0]
    )
    h = state[ids]
    if previous is not None:
        inputs = u.flatten(0, 1)[torch.as_tensor(lookup, device=device)]
        h = h + torch.bmm(inputs.reshape(len(ids), 1, -1), previous[ids]).squeeze(1)
    return u, ids, edge, h, bonds


@torch.enable_grad()
def grouped_response(crystal, plan, embedding, update, metadata, *, tile, row_batch, group_size):
    """Differentiate all one-hop receiver functions with shared row seeds."""
    dev = embedding.device
    states, adjoints, energy, forces, vectors = primal(crystal, plan, embedding, update)
    acc = ImageAccumulator(plan, dev)
    previous = None
    for k, adjoint in enumerate(adjoints, 1):
        state = states[k - 1].detach()
        next_layer = None
        if k < plan.depth:
            next_layer = state.new_zeros(plan.n, 3 * max(plan.counts[k]), adjoint.size(1))
        for start in range(0, plan.n, group_size):
            group = range(start, min(start + group_size, plan.n))
            u, ids, edge, h, bond = _project(plan, k, group, state, vectors, previous)
            y = check_features(update(k, ids, h, bond, edge, len(group)), len(group))
            pairs = [tuple(torch.as_tensor(x, device=dev) for x in plan.pairs(k, i)) for i in group]
            adj = adjoint[group.start : group.stop]
            batch = min(tile, row_batch) if row_batch is not None else None
            result = contract_rows(y, u, adj, next_layer is not None, batch)
            for lo, hi, derivatives in result:
                if next_layer is not None:
                    next_layer[group.start : group.stop, lo:hi] = derivatives[1].transpose(0, 1)
                for j, (left, right) in enumerate(pairs):
                    end = min(hi, len(left) * 3)
                    if end > lo:
                        acc.add(
                            left[lo // 3 : end // 3],
                            right,
                            derivatives[0][: end - lo, j, : len(right)],
                        )
        previous = next_layer
    return acc.result(
        crystal,
        metadata,
        energy,
        forces,
        row_batch=row_batch,
        derivative="independent receiver groups with shared Cartesian seeds",
    )
