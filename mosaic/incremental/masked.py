"""Differentiate a group of changing terminal energies as one scalar.

No hidden state is shared between these scalar problems. The immutable
anchor can memoize its old answer for the exact same set of site identities.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from mosaic import Crystal
from mosaic import _omat as native_omat
from mosaic._edge import edge_response
from mosaic._linear import tangent_action
from mosaic._support import Support

from .changes import Unsupported
from .root_jet import Partial, partial


@dataclass(frozen=True)
class Group:
    roots: frozenset
    contribution: Partial | None

    def keys(self):
        return self.roots

    @property
    def bytes(self):
        a = self.contribution
        return 0 if a is None else 8 + sum(x.nbytes for x in (a.indices, a.arcs, a.X, a.forces))


def check(frame):
    net, p = frame.model, frame.plan
    if net.name == "mace":
        if net.product_layout == "portable":
            raise Unsupported("expected the native OMAT product layout")
    elif not (net.affine and net.name in ("nequip", "sevennet")):
        raise Unsupported("no qualified affine terminal mask")
    # Restrict the largest possible masked derivative allocation in advance.
    if p.length * 72 > 256 * 2**20:
        raise Unsupported("masked derivative grid would exceed the workspace limit")
    if not frame.walk.symmetric:
        raise Unsupported("aggregate requires nonempty symmetric adjacency")


def _omat(frame, roots):
    p = frame.plan
    view = SimpleNamespace(
        model=frame.model,
        crystal=frame.crystal,
        n=p.n,
        depth=p.depth,
        src=p.src,
        dst=p.dst,
        S=p.S,
        walk=frame.walk,
        edges=p.edges,
        types=torch.as_tensor(frame.types),
    )
    # The release's signed-box coefficients give a safe initial code for the
    # existing 03 interval accumulator. Its own address checks still apply.
    code = None, p.out_mult * p.n, np.arange(p.n)
    return partial(view, sorted(frame.index[u] for u in roots), code)


def _crop(frame, roots):
    """Induce a finite set of basis sites, retaining all directed image edges."""
    sites = set(roots)
    for _ in range(frame.depth):
        sites = frame.predecessors(sites)
    ix = np.array(sorted(frame.index[u] for u in sites), np.int64)
    rank = np.full(frame.n, -1, np.int64)
    rank[ix] = np.arange(len(ix))
    p = frame.plan
    src, dst = rank[p.src], rank[p.dst]
    keep = (src >= 0) & (dst >= 0)
    crop = Support(len(ix), src[keep], dst[keep], p.S[keep], p.depth)
    mask = np.zeros(len(ix), dtype=np.float64)
    for uid in roots:
        j = rank[frame.index[uid]]
        mask[j] = 1.0
        row, shift = crop.decode(crop.orders[crop.depth][j])
        slots = np.column_stack((np.asarray(frame.ids, np.int64)[ix[row]], shift))
        if set(map(tuple, slots.tolist())) != set(map(tuple, frame.slots(uid).tolist())):
            raise ArithmeticError("missing input after cropping a terminal mask")
    c = frame.crystal
    return ix, Crystal(c.cell, c.positions[ix], c.numbers[ix], c.masses[ix]), crop, mask


class _Terminal:
    """Scale only the terminal readout and pair energy of each receiver."""

    def __init__(self, inner, mask, plan, types, crystal):
        self.inner, self.mask = inner, mask
        src, dst = (
            torch.as_tensor(x, dtype=torch.long, device=types.device) for x in (plan.src, plan.dst)
        )
        self.src, self.dst = src, dst
        # Tangents of the preactivation are unchanged. Use the original
        # accelerator only when its own factory certifies this layer.
        x = torch.tensor(crystal.positions, device=types.device)
        vectors = x[src] - x[dst] - torch.as_tensor(plan.S @ crystal.cell, device=types.device)
        action = tangent_action(inner, types, torch.stack((dst, src)), vectors)
        if action is not None:
            self.mosaic_tangent = lambda ty, dh, edge, r: action(dh)

    def pre(self, types, h, edge, r):
        z, pair = self.inner.pre(types, h, edge, r)
        if pair is not None:
            # edge_response creates two center copies, then one private
            # center and one sender per edge. The pair term is at the center.
            n, m = len(self.mask), len(self.src)
            i = torch.arange(2 * n, 2 * n + m, device=h.device)
            if not torch.equal(edge, torch.stack((i, i + m))) or pair.shape != (2 * n + 2 * m, 1):
                raise ArithmeticError("unexpected split pair layout")
            w = torch.cat((self.mask, self.mask, self.mask[self.dst], self.mask[self.src]))
            pair = pair * w
        return z, pair

    def finish(self, types, z, old):
        y = self.inner.finish(types, z, old)
        if y.shape != self.mask.shape:
            raise ValueError("non-scalar final receiver")
        return self.mask * y


def _edge(frame, roots):
    start = perf_counter()
    net = frame.model
    ix, c, p, weight = _crop(frame, roots)
    dev = net.device
    w = torch.as_tensor(weight[:, None], device=dev)
    ty = torch.as_tensor(frame.types[ix], device=dev)
    embedding, fn = net._inputs(ty)
    types, steps = net._affine_steps(ty)
    steps = list(steps)
    steps[-1] = _Terminal(steps[-1], w, p, types, c)

    def update(k, sites, h, r, edges, count):
        y = fn(k, sites, h, r, edges, count)
        if k < p.depth:
            return y
        if count != p.n or y.numel() != p.n:
            raise ArithmeticError("incomplete scalar receiver pass")
        return w * y.reshape(-1, 1)

    t = perf_counter()
    cap = 4 if dev.type == "cpu" else 16
    fc = edge_response(
        c, p, embedding, update, (types, steps), {}, tile=net.tile, row_batch=min(net.tile, cap)
    )
    part = _extract(ix, fc)
    return part, {
        "plan_s": t - start,
        "elapsed_s": perf_counter() - start,
        "sites": len(c),
        "edges": len(p.src),
        "blocks": len(part.X),
        "tangents": fc.metadata["tangent_layers"],
    }


def _extract(ix, fc):
    n = len(ix)
    raw = fc.B.reshape(len(fc.R), n, 3, n, 3).transpose(0, 1, 3, 2, 4)
    t0, a, b = np.nonzero(np.any(raw != 0, axis=(3, 4)))
    return Partial(
        ix,
        np.column_stack((ix[a], ix[b], fc.R[t0])),
        raw[t0, a, b],
        fc.metadata["energy_eV"],
        fc.forces,
    )


class _MaceMask:
    """Leave all interactions intact and change only the scalar objective."""

    def __init__(self, model, weights):
        self.model = model
        self.weights = weights

    def __getattr__(self, key):
        return getattr(self.model, key)

    def atomic_energies_fn(self, attrs):
        offsets = self.model.atomic_energies_fn(attrs)
        if offsets.shape != (len(self.weights), len(getattr(self.model, "heads", ("Default",)))):
            raise ArithmeticError("invalid OMAT offset table")
        return offsets * self.weights[:, None]

    def scale_shift(self, values, heads):
        # In v0.6.1 MaceJet this covers the two readouts and the pair energy.
        # diagonal_readout also calls it for both independent curvature checks.
        out = self.model.scale_shift(values, heads)
        if out.shape != self.weights.shape:
            raise ArithmeticError("invalid OMAT site energies")
        return out * self.weights


def _cuda_omat(frame, roots):
    """Evaluate the old or new mask with stock CUDA OMAT on its predecessor closure."""
    start = perf_counter()
    net = frame.model
    ix, c, p, weight = _crop(frame, roots)
    w = torch.as_tensor(weight, device=net.device)
    types = torch.as_tensor(frame.types[ix], device=net.device)
    view = SimpleNamespace(
        model=_MaceMask(net.model, w),
        head_index=net.head_index,
        product_layout=net.product_layout,
        device=net.device,
        species=net.species,
        depth=net.depth,
        tile=net.tile,
    )
    t = perf_counter()
    fc = native_omat.build(view, c, p, types, {"engine": "omat"})
    if not fc.metadata["serial_seeds"] or not fc.metadata["diagonal_readout"]:
        raise ArithmeticError("unexpected CUDA OMAT derivative route")
    part = _extract(ix, fc)
    return part, {
        "plan_s": t - start,
        "elapsed_s": perf_counter() - start,
        "sites": len(c),
        "edges": len(p.src),
        "blocks": len(part.X),
        "cuda_omat": True,
    }


@torch.enable_grad()
def calculate(frame, roots):
    roots = frozenset(roots)
    if not roots:
        return Group(roots, None), {"roots": 0}
    if not roots <= frame.index.keys():
        raise ValueError("absent root")
    context = (
        torch.jit.optimized_execution(False) if frame.model.device.type == "cuda" else nullcontext()
    )
    with context:
        if frame.model.name == "mace" and frame.model.device.type == "cuda":
            contribution, info = _cuda_omat(frame, roots)
        elif frame.model.name == "mace":
            contribution, info = _omat(frame, roots)
        else:
            contribution, info = _edge(frame, roots)
    return Group(roots, contribution), dict(info, roots=len(roots))
