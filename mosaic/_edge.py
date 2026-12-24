"""Image derivatives for affine message passing followed by a local update.

At fixed atom types each preactivation is a sum
    z_i = s_i(h_i) + sum_e m_e(h_j, r_e).
s and m are affine in h. Geometry, the subsequent node function f(z_i,h_i)
and any additive final pair potential may be nonlinear. Separate copies of
the senders let us differentiate every bond with the *same* three seeds.
Only the site-local f sees all the directions in the enlarged image support.
"""

import numpy as np
import torch
from torch.autograd import grad

from ._grouped import _check, _contract, primal
from ._images import ImageAccumulator
from ._linear import tangent_action
from .ifc import IFCs


def _geometry(dr, inputs):
    """Each row of dr belongs to a different bond with independent inputs."""
    # A linear bond term has zero second derivative. When the geometry
    # enters additively, its mixed derivative with h also vanishes.
    rows = []
    for d in dr.sum(0):
        row = (
            grad(d, inputs, retain_graph=True, allow_unused=True)
            if d.requires_grad
            else (None,) * len(inputs)
        )
        rows.append(
            tuple(torch.zeros_like(x) if r is None else r for r, x in zip(row, inputs, strict=True))
        )
    return tuple(torch.stack(items, 1) for items in zip(*rows, strict=True))


def _local(plan, k, device):
    """Gather incoming slots into a padded receiver support. Slot 0 is self."""
    width = max(plan.counts[k])
    previous = max(plan.counts[k - 1])
    size = plan.n + len(plan.src)
    mapping = np.zeros((size, previous), dtype=np.int64)
    direct = np.empty(len(plan.src), dtype=np.int64)
    for i, edges in enumerate(plan.edges):
        first = i * width
        cols, cols_prev = plan.gather(k, i)
        direct[edges] = first + cols
        m = plan.counts[k - 1][i]
        mapping[i, :m] = first + np.arange(m)
        for e, order in zip(edges, cols_prev):
            mapping[plan.n + e, : len(order)] = first + order
    return (width, torch.as_tensor(direct, device=device), torch.as_tensor(mapping, device=device))


def _bond_blocks(acc, plan, pairs, direct, shifted, K, mixed):
    """Deposit both orientations of the two ordered mixed derivatives."""
    w = max(pairs[0].shape[1], 1)
    center = torch.as_tensor(plan.dst, device=K.device, dtype=torch.long) * w
    left, right = (p.flatten() for p in pairs)

    def add(a, b, H, sign):
        acc.grid.index_add_(0, (left[a] + right[b]).flatten(), H.reshape(-1, 9), alpha=sign)

    for i, sign in ((direct, 1), (center, -1)):
        add(i, direct, K, sign)
        add(i, center, K, -sign)
        if mixed is not None:
            add(i[:, None], shifted, mixed, sign)
            add(shifted, i[:, None], mixed.transpose(-1, -2), sign)


def _pairs(plan, k, width, dev):
    slots = np.zeros((2, plan.n, width), dtype=np.int64)
    for i in range(plan.n):
        slots[:, i, : plan.counts[k][i]] = plan.pairs(k, i)
    return torch.as_tensor(slots, device=dev)


def _mixed(partials, prev, src, plan):
    """Contract the geometry-feature term without an edge-sized copy of prev.

    Tiny cases use a single batched multiply. For larger supports stack
    the three rows of every outgoing edge at each sender and reuse its
    original derivative matrix across all of them.
    """
    if len(src) * prev.size(1) * prev.size(2) <= 2**22:
        return torch.bmm(partials, prev[src].transpose(1, 2))
    result = prev.new_empty(len(src), 3, prev.size(1))
    order = np.argsort(plan.src, kind="stable")
    indices = torch.as_tensor(order, device=prev.device)
    lo = 0
    for site, count in enumerate(np.bincount(plan.src)):
        if count:
            edges = indices[lo : lo + count]
            values = partials[edges].flatten(0, 1) @ prev[site].T
            result[edges] = values.reshape(count, 3, -1)
            lo += count
    return result


def _transport(plan, sender, prev, h, values, partial, adj, order, dz, batch, tile, action):
    """Share the smaller of channel or image bases, if storage permits.

    A custom linear action pushes tangents of primitive sites through
    independent messages. Otherwise use derivatives of the preactivation
    on private feature slots. No receiver output is differentiated twice.
    """

    def push(seed):
        return grad(partial, adj, seed, retain_graph=True)[0]

    def pull(seed):
        return grad(values, h, seed, retain_graph=True)[0]

    rows, inputs = h.shape
    outputs = values.size(1)
    width = inputs if action else min(inputs, outputs)
    if action:

        def apply(t):
            local, bond = action(t)
            if (
                local.shape != (plan.n, t.size(1), outputs)
                or bond.shape != (rows - plan.n, t.size(1), outputs)
                or local.dtype != h.dtype
                or bond.dtype != h.dtype
            ):
                raise ValueError("invalid shapes or precision in affine tangent action")
            return torch.cat((local, bond))

        # Compare one independent direction per input channel and atom
        # with a JVP through the complete native operator on every build.
        probe = torch.arange(plan.n * inputs, device=h.device, dtype=h.dtype).cos()
        probe = probe.reshape(plan.n, 1, inputs)
        expected = push(probe[:, 0][sender])
        if not torch.allclose(apply(probe)[:, 0], expected, rtol=1e-10, atol=1e-11):
            raise ValueError("affine tangent action disagrees with the preactivation derivative")
        batch = max(1, min(64, 2**22 // (3 * rows * max(inputs, outputs))))
    else:
        batch = min(batch, max(1, 2**19 // (rows * max(inputs, outputs))))

    if prev.size(1) <= width or rows * inputs * outputs > 2**26:
        step = min(batch, tile)
        for lo in range(0, order.size(1), step):
            hi = min(lo + step, order.size(1))
            seeds = prev[:, 3 * lo : 3 * hi]
            if action:
                delta = apply(seeds)
            else:
                delta = torch.vmap(push)(seeds[sender].transpose(0, 1)).transpose(0, 1)
            dz.index_add_(0, order[:, lo:hi].flatten(), delta.reshape(-1, 3, outputs))
        return

    matrix = prev.new_empty(rows, inputs, outputs)
    for lo in range(0, width, 3 * batch):
        hi = min(lo + 3 * batch, width)
        seeds = prev.new_zeros(hi - lo, width)
        seeds.diagonal(offset=lo).fill_(1)
        if action:
            matrix[:, lo:hi] = apply(seeds.expand(plan.n, -1, -1))
        else:
            seeds = seeds[:, None, :].expand(-1, rows, -1)
            if inputs < outputs:
                matrix[:, lo:hi] = torch.vmap(push)(seeds).transpose(0, 1)
            else:
                matrix[:, :, lo:hi] = torch.vmap(pull)(seeds).permute(1, 2, 0)
    cart = torch.arange(3, device=h.device)
    # Multiply by a sender's derivatives once for its full outgoing group.
    # Only the scatter addresses change when crossing a periodic boundary.
    for i in range(plan.n):
        ids = np.r_[i, plan.n + np.flatnonzero(plan.src == i)]
        indices = torch.as_tensor(ids, device=h.device)
        weights = matrix[indices].transpose(0, 1).reshape(inputs, -1)
        step = min(tile, max(1, 2**23 // (3 * weights.size(1))))
        target = order[indices].T
        for lo in range(0, len(target), step):
            hi = min(len(target), lo + step)
            y = prev[i, 3 * lo : 3 * hi] @ weights
            dest = target[lo:hi, None, :] * 3 + cart[:, None]
            dz.view(-1, outputs).index_add_(0, dest.flatten(), y.view(-1, outputs))


def _site_projection(
    step, types, z, old, adjoint, dz, previous, residual, acc, pairs, counts, *, final, tile, batch
):
    """Take derivatives only in the feature space of an individual site.

    Avoid differentiating through a large, constant displacement projection
    for every Cartesian seed. The projection itself is a matrix product.
    """
    n, features = z.shape
    width = dz.size(0) // n
    z = z.detach()
    U = dz.view(n, 3 * width, -1)
    if residual:
        # Every old label is a prefix of the receiver's new support.
        x = torch.cat((z, old), dim=1).requires_grad_()
        U = z.new_zeros(n, 3 * width, x.size(1))
        U[:, :, :features] = dz.view(n, 3 * width, -1)
        U[:, : previous.size(1), features:] = previous
        y = step.finish(types, x[:, :features], x[:, features:])
    else:
        x = z.requires_grad_()
        y = step.finish(types, x, old)
    y = _check(y, n)
    next_state = None if final else y.new_zeros(n, 3 * width, y.size(1))
    # Seeds are independent across sites. Keep large feature spaces in
    # directional form. Otherwise evaluate the full local maps just once.
    if 3 * width > x.size(1) and n * x.size(1) * (x.size(1) + y.size(1)) <= 2**25:
        from ._fields import _partials

        jac, curvature = _partials(y, x, adjoint, min(96, 3 * batch))
        if not final:
            torch.bmm(U, jac, out=next_state)
        hv = torch.bmm(U, curvature)
        chunk = min(tile, max(1, 2**18 // width))
    else:
        from ._fields import _directions

        pull = _directions(y, x, adjoint)
        hv = None
        chunk = batch

    for lo in range(0, width, chunk):
        hi = min(width, lo + chunk)
        rows = slice(3 * lo, 3 * hi)
        if hv is None:
            left, j = pull(U[:, rows])
            if not final:
                next_state[:, rows] = j
        else:
            left = hv[:, rows]
        for i, count in enumerate(counts):
            end = min(count, hi)
            if end > lo:
                blocks = left[i, : 3 * (end - lo)] @ U[i, : 3 * count].T
                acc.add(pairs[0, i, lo:end], pairs[1, i, :count], blocks)
    return next_state


@torch.enable_grad()
def edge_response(crystal, plan, embedding, update, split, metadata, *, tile, row_batch):
    """Split all receivers into isolated centers and independent one-edge centers."""
    dev, n = embedding.device, plan.n
    state, adjoints, energy, forces, vectors = primal(crystal, plan, embedding, update)
    src, dst = (torch.as_tensor(x, device=dev, dtype=torch.long) for x in (plan.src, plan.dst))
    basis = torch.arange(n, device=dev)
    sender = torch.cat((basis, src))
    owner = torch.cat((basis, dst))
    slots = torch.cat((basis, basis, dst, src))
    m = len(src)
    # The extra n zero centers remove any feature-independent intercept,
    # including modality-dependent shifts. Each receiver gets only one edge.
    center = torch.arange(2 * n, 2 * n + m, device=dev)
    edges = torch.stack((center, center + m))
    acc = ImageAccumulator(plan, dev)
    prev = None
    tangent_layers = 0
    link = torch.stack((dst, src))
    batch = min(tile, row_batch)
    for k, adjoint in enumerate(adjoints, 1):
        old = state[k - 1]
        h = old[sender].requires_grad_(k > 1)
        r = vectors.detach().requires_grad_()
        inputs = torch.cat((h[:n], h.new_zeros(n + m, h.size(1)), h[n:]))
        types, steps = split
        step = steps[k - 1]
        pre, pair = step.pre(types[slots], inputs, edges, r)
        messages = pre[2 * n : 2 * n + m] - pre[n : 2 * n][dst]
        values = torch.cat((pre[:n], messages))
        z = pre[:n].detach().index_add(0, dst, messages.detach()).requires_grad_()
        skip = old.detach().requires_grad_()
        y = _check(step.finish(types, z, skip), n)
        if pair is not None:
            if k != plan.depth:
                raise ValueError("edge engine requires terminal pair energy")
            pair = pair[center]
            y = y.index_add(0, dst, pair.detach())
        if not torch.allclose(y, state[k], atol=1e-10, rtol=1e-10):
            raise ValueError("affine decomposition changed a receiver output")
        alpha, residual = grad(y, (z, skip), adjoint, allow_unused=True)
        if alpha is None:
            raise ValueError("edge finish must use its preactivation")
        a = alpha[owner].requires_grad_()
        if not values.requires_grad:
            values = values + 0 * r.sum()
        outputs, weights = (values,), (a,)
        if pair is not None:
            outputs += (pair if pair.requires_grad else pair + 0 * r.sum(),)
            weights += (adjoint[dst],)
        extra = (h,) if k > 1 else ()
        dr, *dh = grad(outputs, (r, *extra), weights, create_graph=True, allow_unused=True)
        if dr is None:
            dr = torch.zeros_like(r)
        J, K, *B = _geometry(dr, (a, r, *extra))
        width, direct, order = _local(plan, k, dev)
        pairs = _pairs(plan, k, width, dev)
        dz = z.new_zeros(n * width, 3, z.size(1))
        dz.index_add_(0, direct, J[n:])
        dz.index_add_(0, width * dst, J[n:], alpha=-1)
        mixed = None
        if prev is not None:
            # Transport each sender's actual old support, before padding
            # and gathering into the (often much larger) receiving support.
            mixed = _mixed(B[0][n:], prev, src, plan)
            mixed = mixed.reshape(m, 3, order.size(1), 3).transpose(1, 2)

            # A pure residual step can pass h only through finish.
            if dh[0] is not None:
                action = tangent_action(step, types, link, vectors)
                tangent_layers += int(action is not None)
                _transport(plan, sender, prev, h, values, dh[0], a, order, dz, batch, tile, action)
                del action

        _bond_blocks(acc, plan, pairs, direct, order[n:], K, mixed)
        if width > 48:
            prev = _site_projection(
                step,
                types,
                z,
                old,
                adjoint,
                dz,
                prev,
                prev is not None and residual is not None,
                acc,
                pairs,
                plan.counts[k],
                final=k == plan.depth,
                tile=tile,
                batch=batch,
            )
            continue
        # Project just the inexpensive site-local nonlinearity.
        u = old.new_zeros(n, width, 3, requires_grad=True)
        du = u.reshape(n, 1, -1)
        z = z.detach() + torch.bmm(du, dz.view(n, 3 * width, -1)).squeeze(1)
        residual = old
        if prev is not None:
            residual = old + torch.bmm(du[:, :, : prev.size(1)], prev).squeeze(1)
        out = _check(step.finish(types, z, residual), n)
        prev = None if k == plan.depth else out.new_zeros(n, 3 * width, out.size(1))
        for lo, hi, derivatives in _contract(out, u, adjoint, prev is not None, batch):
            for i, count in enumerate(plan.counts[k]):
                end = min(hi, 3 * count)
                if end > lo:
                    if prev is not None:
                        prev[i, lo:end] = derivatives[1][: end - lo, i]
                    acc.add(
                        pairs[0, i, lo // 3 : end // 3],
                        pairs[1, i, :count],
                        derivatives[0][: end - lo, i, :count],
                    )

    R, blocks = acc.finish()
    meta = dict(
        metadata,
        energy_eV=energy,
        dtype="float64",
        plan=plan.cost(),
        tangent_layers=tangent_layers,
        derivative="affine edge transport and projected site curvature",
    )
    return IFCs(crystal, R, blocks, meta, forces)
