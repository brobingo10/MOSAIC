"""Bridge to TACE's dedicated quotient, gate and ACE kernels.

The signed geometry here is destination minus source. All mixed deposits
and the terminal reciprocal polarization remain those of the release.
"""

from types import SimpleNamespace

import numpy as np
import torch

from mosaic import IFCs
from mosaic._support import Support
from mosaic._tace import lifted as base
from mosaic._tace.angular import edge_map
from mosaic._tace.linearize import require

from . import tace_jet
from .angular import Packed, sectors
from .eligibility import preserve_tace_graph
from .frames import SlotFrame
from .representations import contiguous


def group_kernel(jet, layer):
    """Materialize only the per-path kernels needed by the native convolution."""
    tp = layer.layer.rejector.tp
    op = Packed(tp, layer.angular, layer.weights)
    dst = edge_map(jet.dst, jet.n)
    items = []
    for sl, terms, W in op.grouped():
        p = terms[0]
        require(p.channels == 64, "wrong TACE multiplicity")
        widths = [q.dout for q in terms]
        w = torch.cat((W, W.new_zeros((1, *W.shape[1:]))))[dst]
        w = w.permute(0, 2, 1, 3, 4).contiguous().view(jet.n * p.channels, -1, sum(widths))
        items.append((sl, p.din, [q.target for q in terms], widths, w))
    return SimpleNamespace(tp=tp, slices=items, probes=op.probes)


def _expand(frame, values, layout):
    return frame.expand(frame.recover(values, layout), layout)


@torch.no_grad()
def lift(jet, p, tile, g, stats, direction, products=None):
    acc = base.Accumulator(p, jet.device)
    sites = base.Accumulator(p, jet.device)
    acc.edges(jet)
    prev = skip = None
    for k, lr in enumerate(jet.layers, 1):
        for hess in [lr.ace[1], lr.readout_K] if lr.last else [lr.ace[1]]:
            require(bool((hess - hess.mT).abs().amax() < 1.0e-10), "local Hessian asymmetry")
        kernel = None
        if k > 1:
            acc.mixed(jet, k, prev)
            kernel = group_kernel(jet, lr)
            stats["angular_probes"].append(kernel.probes)
        linear = base.matrices(jet, lr, k, torch.float64)
        nxt = residuals = None
        if not lr.last:
            nxt = jet.r.new_empty((p.total[k] + 1, 3, 2304))
            nxt[-1].zero_()
            residuals = jet.r.new_empty((p.total[k], 3, 64 if k == 4 else 2304))
            L = jet.layers[k].layer
            up_layout = sectors(L.linear_up.linear.irreps_out)
            skip_layout = sectors(L.resnetBB.linear.irreps_out)
        factor_layout = [(385, 0), *sectors(lr.prod.aces[0].irreps_in1)]
        if lr.last:
            factor_layout += sectors(lr.prod.linear.linear.irreps_out)
        probes = 0
        reduced = 0
        for i in g.rep:
            f = SlotFrame(g, p, k, i, directions=direction)
            probes += f.width
            reduced += len(f.rep)
            col, send = p.slots(k, i)
            geo = base.direct_part(lr, i, p.edges[i], col, torch.float64)
            lin = linear[i]
            dm = jet.r.new_zeros((len(f.rep), 3, lr.J.size(-1)))
            dd = dm.new_zeros((len(f.rep), 3, 1))
            for lo in range(0, len(f.rep), tile):
                rows = slice(lo, lo + tile)
                which = f.rep[rows]
                if k > 1:
                    idx = torch.as_tensor(np.ascontiguousarray(send[:, which]), device=jet.device)
                    v = base.convolution(kernel, i, idx, prev, lin["down"])
                    dm[rows] = v.reshape(len(which), 3, -1)
            direct = np.flatnonzero(f.rep < len(geo))
            packet = geo[f.rep[direct]]
            dm[direct] += packet[:, :, :-1]
            dd[direct] = packet[:, :, -1:]
            d, e = f.sample(dm), f.sample(dd)
            residual = None
            if skip is not None:
                rt = skip.new_zeros((len(f.rep), 3, skip.size(-1)))
                old = np.flatnonzero(f.rep < p.counts[k - 1][i])
                rt[old] = skip[p.cuts[k - 1][i] + f.rep[old]]
                residual = f.sample(rt)
            # The full right factor has its own action. Only the left factor
            # is replaced by a weighted dual before averaging over the group.
            parts = []
            for lo in range(0, f.width, 3 * tile):
                rows = slice(lo, lo + 3 * tile)
                block = None if residual is None else residual[rows]
                parts.append(base.site_tangent(lr, lin, i, d[rows], e[rows], block, torch.float64))
            h, A, B = [torch.cat(values) for values in zip(*parts, strict=True)]
            require(
                A.shape == B.shape and A.size(1) == sum(m * (2 * l + 1) for m, l in factor_layout),
                "unsupported factor layout",
            )
            if products is None:
                right = _expand(f, B, factor_layout)
                f.deposit(sites, A, right, tile)
            else:
                args = [[(385, (0, 1))], lr.prod.aces[0].irreps_in1]
                if lr.last:
                    args.append(lr.prod.linear.linear.irreps_out)
                products.deposit(
                    f,
                    sites,
                    A,
                    B,
                    contiguous(*args),
                    lambda f=f, B=B, factor_layout=factor_layout: _expand(f, B, factor_layout),
                    tile,
                )
            if nxt is not None:
                for storage, key, layout in (
                    (nxt, "up", up_layout),
                    (residuals, "skip", skip_layout),
                ):
                    X = _expand(f, lin[key](h), layout)
                    for dst, val in f.receivers(X, layout):
                        a, b = p.cuts[k][dst : dst + 2]
                        storage[a:b] = val
        stats["directions"].append([3 * p.total[k], 3 * reduced, probes])
        prev, skip = nxt, residuals
    g.average(p, sites.grid)
    acc.grid += sites.grid
    return acc.finish(quadratic=True)


@torch.enable_grad()
def response(net, c, p, meta, g, products=None):
    atoms = c.to_ase()
    b = preserve_tace_graph(net, c, p)
    src, dst = b.edge_index.cpu().numpy()
    shift = b.edge_shifts.cpu().numpy()
    p = Support(len(c), src, dst, shift, net.depth)
    if g is not None:
        g.edge_permutations(p)
    jet = tace_jet.build(net, atoms, b)
    stats = {"directions": [], "angular_probes": []}
    if g is None:
        R, B = base.lift(jet, p, net.tile)
    else:
        R, B = lift(jet, p, net.tile, g, stats, True, products)
    meta.update(
        plan=p.cost(2304),
        energy_eV=jet.energy,
        angular="native checkpoint buffers promoted to FP64",
        torch_default_dtype=str(torch.get_default_dtype()),
        updated_buffers=net.constants[0],
        max_buffer_delta=net.constants[1],
        derivative="native TACE with shared image frame",
        **stats,
    )
    return IFCs(c, R, B, meta, jet.forces.cpu().numpy())
