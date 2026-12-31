"""Shared native pre/finish edge tape for affine-sender networks.

The primitive pass and private-slot intercept convention follow v0.6.1.
Join the bond derivatives before any image expansion, then choose transport
and site factors from the available linear and symmetry structure.
"""

import numpy as np
import torch

from mosaic._derivatives import check_features, directions, partials, primal
from mosaic._edge import _bond_blocks, _local, _mixed, _pairs, _transport
from mosaic._images import ImageAccumulator
from mosaic._linear import tangent_action

from .action import packed_action
from .angular import hidden_layout, sectors
from .frames import SlotFrame
from .images import product
from .representations import contiguous
from .reuse import isolate, site_rows


def _direct_reps(p, k, frames, direct, J):
    """Deposit direct bonds only into the representative coordinates, including self."""
    width = max(len(f.rep) for f in frames)
    dz = J.new_zeros((len(frames), width, 3, J.size(-1)))
    for j, f in enumerate(frames):
        edges = p.edges[f.i]
        physical = direct[edges] - f.i * max(p.counts[k])
        mapping = np.full(f.size, -1, dtype=np.int64)
        mapping[f.rep] = np.arange(len(f.rep))
        cols = torch.as_tensor(mapping, device=physical.device)[physical]
        rows = J[edges]
        active = cols >= 0
        dz[j].index_add_(0, cols[active], rows[active])
        if f.rep[0] != 0:
            raise ArithmeticError("receiver must be a fixed slot")
        dz[j, 0] -= rows.sum(0)
    return dz.flatten(0, 1)


def _finish(
    lr,
    types,
    U,
    prev,
    frame,
    acc,
    p,
    k,
    tile,
    stats,
    compact,
    products,
    previous_layout,
):
    """Keep z, skip and any mixed gate terms in one feature coordinate system."""
    n, width, features = p.n, max(p.counts[k]), U.size(-1)
    short = products is not None
    idx = np.arange(n) if frame is None else np.array([f.i for f in frame])
    cached = hasattr(lr, "site") and len(idx) == n
    z, old = lr.z[idx], lr.old[idx]
    if short:
        if not compact or not frame:
            raise ArithmeticError("two-sided site needs representative incoming slots")
        gate = getattr(lr.step, "gate", None)
        pre = getattr(gate, "gate", gate).irreps_in if gate is not None else None
        if pre is None and not hasattr(lr.step, "sender"):
            raise ArithmeticError("unknown site factor representation")
        coords = [pre if pre is not None else [(features, (0, 1))]]
        V = U
        if lr.residual:
            if previous_layout is None and not hasattr(lr.step, "sender"):
                raise ArithmeticError("unknown residual representation")
            coords.append(
                previous_layout if previous_layout is not None else [(old.size(1), (0, 1))]
            )
            V = U.new_zeros((*U.shape[:-1], features + old.size(1)))
            V[..., :features] = U
            for m, f in enumerate(frame):
                valid = f.rep < p.counts[k - 1][f.i]
                skip = prev[f.i].view(-1, 3, old.size(1))
                V[m, np.flatnonzero(valid), :, features:] = skip[f.rep[valid]]
        law = contiguous(*coords, polar=frame[0].g.kind == "metric")
        if not cached:
            x = (torch.cat((z, old), 1) if lr.residual else z).requires_grad_()
            y = lr.step.finish(types[idx], x[:, :features], x[:, features:] if lr.residual else old)
    elif lr.residual:
        V = U.new_zeros(len(idx), width, 3, features + old.size(1))
        V[:, :, :, :features] = U[idx]
        V[:, : prev.size(1) // 3, :, features:] = prev[idx].reshape(len(idx), -1, 3, old.size(1))
        if not cached:
            x = torch.cat((z, old), 1).requires_grad_()
            y = lr.step.finish(types[idx], x[:, :features], x[:, features:])
    else:
        V = U if frame is None else U[idx]
        if not cached:
            x = z.requires_grad_()
            y = lr.step.finish(types[idx], x, old)
    if cached:
        x, y = lr.x, lr.y
    y = check_features(y, len(idx))
    if frame is None:
        packed = V.flatten(1, 2)
        size = packed.size(1)
    else:
        size = max(f.width for f in frame)
        packed = x.new_zeros((len(idx), size, x.size(1)))
        for m, f in enumerate(frame):
            packed[m, : f.width] = f.sample(V[m, : len(f.rep)] if short else V[m, f.rep])
    stats["directions"].append([3 * p.total[k], len(packed) * size])
    adj = lr.adj[idx]
    full = packed.size(1) > x.size(1) and len(x) * x.size(1) * (x.size(1) + y.size(1)) <= 2**23
    step = min(128, max(1, 2**20 // (len(idx) * (x.size(1) + y.size(1)))))
    if not packed.size(1):
        hv = packed
        cont = packed.new_empty(len(idx), 0, y.size(1)) if k < p.depth else None
    elif cached:
        hv, cont = site_rows(lr, packed, step, full)
        if k == p.depth:
            cont = None
    elif full:
        jac, curv = partials(y, x, adj, 64)
        hv = torch.bmm(packed, curv)
        cont = torch.bmm(packed, jac) if k < p.depth else None
    else:
        pull = directions(y, x, adj)
        a, b = zip(*(pull(piece) for piece in packed.split(step, dim=1)), strict=True)
        hv = torch.cat(a, dim=1)
        cont = torch.cat(b, dim=1) if k < p.depth else None
    if frame is None:
        for i, count in enumerate(p.counts[k]):
            H = hv[i, : 3 * count]
            B = packed[i, : 3 * count]
            product(
                acc,
                p.orders[k][i],
                H.view(count, 3, -1),
                B.view(count, 3, -1),
                tile=tile,
            )
            del H, B
        return cont
    result = None
    if cont is not None:
        result = y.new_zeros(n, 3 * width, y.size(1))
        layout = sectors(hidden_layout(lr.step))
    for m, f in enumerate(frame):
        if short:

            def full_right(f=f, m=m):
                z = f.expand(V[m, : len(f.rep), :, :features], sectors(pre))
                if not lr.residual:
                    return z
                skip = prev[f.i].view(-1, 3, old.size(1))
                full = z.new_zeros((f.size, 3, old.size(1)))
                cap = p.counts[k - 1][f.i]
                full[:cap] = skip[:cap]
                return torch.cat((z, full), -1)

            products.deposit(f, acc, hv[m, : f.width], packed[m, : f.width], law, full_right, tile)
        else:
            right = V[m, : f.size]
            if compact and prev is not None:
                # Incoming transport filled only the sampled slots. Complete the
                # preactivation before forming an ordered product. The residual
                # input, when present, is already full in the current site frame.
                gate = getattr(lr.step, "gate", None)
                gate = getattr(gate, "gate", gate)
                layout_z = sectors(gate.irreps_in) if gate is not None else None
                right[:, :, :features] = f.expand(right[f.rep, :, :features], layout_z)
            f.deposit(acc, hv[m, : f.width], right, tile)
        if cont is not None:
            X = f.expand(f.recover(cont[m, : f.width], layout), layout)
            for i, value in f.receivers(X, layout):
                result[i, : 3 * len(value)] = value.flatten(0, 1)
    return result


@torch.enable_grad()
def response(
    net,
    c,
    p,
    types,
    meta,
    group,
    *,
    packed=False,
    fused=False,
    active=False,
    index=None,
    audit=False,
    products=None,
):
    compact = group is not None
    maps = index(p) if index is not None else None
    embedding, update = net._inputs(types)
    if audit:
        states, adjoints, energy, forces, r0 = primal(c, p, embedding, update)
    else:
        r0 = torch.as_tensor(
            c.positions[p.src] - c.positions[p.dst] - p.S @ c.cell, device=types.device
        )
    split_types, steps = net._affine_steps(types)
    n = p.n
    src, dst = (torch.as_tensor(a, dtype=torch.long, device=types.device) for a in (p.src, p.dst))
    r = r0.detach().requires_grad_()
    sender = torch.cat((torch.arange(n, device=types.device), src))
    owner = torch.cat((torch.arange(n, device=types.device), dst))
    options = {}
    if fused or active:
        from .nequip_cpu import endpoints

        options["endpoints"] = endpoints
    jet, layers, energy = isolate(
        steps, split_types, embedding, r, src, dst, n, owner, sender, **options
    )
    if audit:
        for lr, state, adj in zip(layers, states[1:], adjoints, strict=True):
            torch.testing.assert_close(lr.y, state, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(lr.adj, adj, atol=1e-10, rtol=1e-10)
    F = r0.new_zeros(n, 3).index_add(0, dst, jet.gradient).index_add(0, src, -jet.gradient)
    if audit:
        torch.testing.assert_close(
            F, torch.as_tensor(forces, device=F.device), atol=1.0e-9, rtol=1.0e-11
        )
    forces = F.cpu().numpy()
    acc = ImageAccumulator(p, net.device)
    sites = acc if group is None else ImageAccumulator(p, net.device)
    stats = {
        "directions": [],
        "angular_probes": [],
        "mixed": 0,
        "joint_bond_rows": 3,
        "isolated_forward": True,
    }
    prev = None
    K = jet.curvature
    for k, (lr, J) in enumerate(zip(layers, jet.jacobians, strict=True), 1):
        if maps is None:
            width, direct, order = _local(p, k, net.device)
            pairs = _pairs(p, k, width, net.device)
        else:
            width, *arrays = maps.cpu(k)
            direct, order, pairs = map(torch.from_numpy, arrays)
        frames = None
        if group is not None:
            frames = [SlotFrame(group, p, k, i) for i in group.rep]
        if products is None:
            dz = r.new_zeros(n * width, 3, lr.z.size(1))
            dz.index_add_(0, direct, J[n:])
            dz.index_add_(0, width * dst, J[n:], alpha=-1)
        else:
            dz = _direct_reps(p, k, frames, direct, J[n:])
        mixed = None
        if prev is not None:
            B = jet.mixed[k - 2]
            if B[:n].abs().max() > 1.0e-10:
                raise ArithmeticError("local term depends on geometry")
            mixed = (
                _mixed(B[n:], prev, src, p).reshape(len(src), 3, order.size(1), 3).transpose(1, 2)
            )
            stats["mixed"] += 1
            if lr.partial is not None:
                edge = torch.stack((dst, src))
                if packed:
                    op = packed_action(
                        lr.step, split_types, edge, r0, getattr(lr, "basis", None), fused=fused
                    )
                    op.check(prev, src, sender, lr.partial, lr.a)
                    stats["angular_probes"].append(getattr(op.kernel, "probes", 0))
                    if fused or active:
                        # The native consistency check was the last use of
                        # the geometry graph. Site VJPs own separate leaves.
                        for layer in layers:
                            del (
                                layer.values,
                                layer.partial,
                                layer.a,
                                layer.h,
                                layer.pair,
                                layer.basis,
                            )
                    if compact and frames is not None:
                        op.incoming(p, k, prev, frames, dz, abbreviated=products is not None)
                    else:
                        op.transport(p, prev, src, order[n:], dz, fused=fused)
                else:
                    op = tangent_action(lr.step, split_types, edge, r0)
                    _transport(
                        p,
                        sender,
                        prev,
                        lr.h,
                        lr.values,
                        lr.partial,
                        lr.a,
                        order,
                        dz,
                        min(net.tile, 16),
                        net.tile,
                        op,
                    )
        _bond_blocks(acc, p, pairs, direct, order[n:], K, mixed)
        K = torch.zeros_like(K)
        prev = _finish(
            lr,
            split_types,
            dz.view(n if products is None else len(frames), -1, 3, dz.size(-1)),
            prev,
            frames,
            sites,
            p,
            k,
            net.tile,
            stats,
            compact,
            products,
            hidden_layout(layers[k - 2].step) if products is not None and lr.residual else None,
        )
    if group is not None:
        group.average(p, sites.grid)
        acc.grid += sites.grid
    return acc.result(c, meta, energy, forces, derivative="joint affine pullback", **stats)
