"""Full image construction from signed edge and receiver representatives."""

import numpy as np
import torch

from mosaic import _omat
from mosaic._tace.angular import channel_back
from mosaic._tace.lifted import Accumulator
from mosaic.ifc import IFCs

from . import cpu
from .angular import sectors
from .mace_joint import Joint
from .mace_symmetry import REDUCE
from .representations import contiguous
from .twosided import Products


def mixed(lr, p, s, i, mapped, previous, acc):
    """Weight each ordered representative bond derivative by its orbit size."""
    old = s.frames[1, i]
    left, right = [torch.as_tensor(t) for t in p.pairs(2, i)]
    edges = p.edges[i][s.pick[i]]
    sources = p.src[edges]
    for j in np.unique(sources):
        loc = np.flatnonzero(sources == j)
        row = s.owner[edges[loc]]
        target = torch.as_tensor(np.stack([mapped[t] for t in s.pick[i][loc]]))
        width = previous[j].size(0) // 3
        values = lr.B[row].flatten(0, 1) @ previous[j].T
        h = values.view(len(loc), 3, width, 3) * s.edges[row, None, None, None]
        h = h.transpose(1, 2).reshape(-1, 9)
        for z, scale in ((left[old.rep[loc + 1]], 2.0), (left[:1], -2.0)):
            ix = z[:, None] + right[target]
            acc.grid.index_add_(0, ix.flatten(), h, alpha=scale)


class Incoming:
    """All physical paths to the sampled slots, sorted by destination."""

    def __init__(self, previous, lr):
        self.tp = tp = lr.layer.conv_tp
        x = _omat.channels(torch.cat(previous), tp.irreps_in1, 128)
        self.x = x.transpose(1, 2).contiguous().view(-1, 3, 4, 128)
        self.unit = channel_back(torch.eye(128, 4, dtype=x.dtype)[None], tp.irreps_in1)

    def add(self, lr, p, s, f, mapped, msg):
        edges = p.edges[f.i]
        weights = lr.weights[edges]
        raw = self.tp(self.unit.expand(len(edges), -1), lr.angular[edges], torch.ones_like(weights))
        kernel = _omat.channels(raw, self.tp.irreps_out, 128)[:, :4].contiguous()
        dest = np.full(f.size, -1, dtype=np.int64)
        dest[f.rep] = np.arange(len(f.rep))
        lengths = np.fromiter(map(len, mapped), dtype=np.int64)
        loc = dest[np.concatenate(mapped)]
        keep = np.flatnonzero(loc >= 0)
        which = np.repeat(np.arange(len(edges)), lengths)[keep]
        offset = lengths.cumsum() - lengths
        take = p.cuts[1][p.src[edges[which]]] + keep - offset[which]
        links = np.column_stack((which, take, loc[keep]))
        links = torch.from_numpy(links[np.argsort(links[:, 2], kind="stable")])
        cpu.links(s.plan, self.x, kernel, weights, links, msg)
        return len(links)


def _factor(x):
    # Convert from [copy, 1+3+5+7] to contiguous e3nn irreps for the
    # existing Cartesian recovery and two-sided product implementation.
    parts = x[:, 1:2049].reshape(len(x), 128, 16).split((1, 3, 5, 7), -1)
    return torch.cat((x[:, :1], *(v.flatten(1) for v in parts), x[:, 2049:]), 1)


def deposit(products, f, acc, a, b, tile):
    layout = [(1, 0), *((128, l) for l in range(4))]
    if f.k == 2:
        layout.append((128, 0))
    bands = contiguous([(n, (l, (-1) ** l)) for n, l in layout])
    x, y = _factor(a), _factor(b)

    def full_right():
        return f.expand(f.recover(y, layout), layout)

    products.deposit(f, acc, x, y, bands, full_right, tile)


@torch.no_grad()
def images(jet, p, tile, reduce):
    s = jet.layout
    acc = Accumulator(p, jet.device)
    acc.edges(jet)
    previous = [None] * p.n
    skip = {}
    count = 0
    products = Products("pair", 96 << 20)
    for k, lr in enumerate(jet.layers, 1):
        if k == 2:
            incoming = Incoming(previous, lr)
        for loc, i in enumerate(s.g.rep):
            f = s.frames[k, i]
            edges = p.edges[i][s.pick[i]]
            rows = s.owner[edges]
            msg = lr.J.new_zeros(len(f.rep), 3, lr.J.size(-1))
            rho = lr.D.new_zeros(len(f.rep), 3, 1)
            msg[0], rho[0] = lr.center[loc], lr.center_d[loc]
            msg[1 : len(rows) + 1], rho[1 : len(rows) + 1] = lr.J[rows], lr.D[rows]
            if k == 2:
                mapped = p.gather(2, i)[1]
                mixed(lr, p, s, i, mapped, previous, acc)
                count += incoming.add(lr, p, s, f, mapped, msg)
            h, a, b = _omat.site(jet, lr, loc, f.sample(msg), f.sample(rho), skip.get(i), None)
            if k == 1:
                nxt = jet.layers[1]
                skip[i] = _omat.element(nxt, h, jet.attrs[loc])
                layout = sectors(nxt.layer.conv_tp.irreps_in1)
                up = nxt.layer.linear_up(h)
                restored = f.expand(f.recover(up, layout), layout)
                for j, values in f.receivers(restored, layout):
                    previous[j] = values.flatten(0, 1)
            deposit(products, f, acc, a, b, tile)
    # The compiled lift uses a small permutation bit mask and clones the
    # complete grid. The general coset lift freezes only active source blocks.
    if reduce and p.n <= 8 and p.length <= 500000 and s.g.order <= 8:
        dims = torch.as_tensor(p.out_dims)
        for ops in s.g._chain():
            pi, b, w = (torch.as_tensor(t[ops]) for t in (s.g.pi, s.g.b, s.g.W))
            cpu.lift(acc.grid, dims, pi, b, w, s.q[ops])
        acc.grid.div_(s.g.order)
    else:
        s.g.average(p, acc.grid)
    return acc.finish(quadratic=True), count, products.log


def build(net, c, p, s, method, meta):
    reduce = method == REDUCE
    jet = Joint(net, c, p, s, reduce=reduce, split=s.split)
    (r, b), links, log = images(jet, p, net.tile, reduce)
    meta.update(
        energy_eV=jet.energy,
        plan=p.cost(),
        dtype="float64",
        mace_engine="omat",
        derivative="joint MACE bond and site derivatives with signed image transport",
        serial_seeds=False,
        diagonal_readout=True,
        gated_interactions=0,
        grouped_angular=False,
        incoming_links=links,
        paired_products=sum(t["choice"] == "paired" for t in log),
    )
    return IFCs(c, r, b, meta, jet.forces)
