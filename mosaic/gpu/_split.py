"""Full-list density MACE with the angular/radial split on CUDA."""

from dataclasses import dataclass

import numpy as np

from mosaic import _omat as stock
from mosaic._accelerate import Unsupported, mace_edges

from . import _omat, _panels, _plan, _scatter
from ._density import Density

_PANEL_BYTES = 64 << 20
_DEFAULT_DENSITY = Density()

# Cost in units of a 3x3 slot pair (nine ~2K dot products). In this
# largest qualified layout a row has three 128-channel projections over
# 16--40 components. The second constant prices a pair of site launches and
# small kernels, conservatively about 0.8 ms on the audited FP64 path.
ROW_COST = 96
SITE_COST = 1 << 15


def edge_workspace(edges, plans=()):
    """Additional storage above the ordinary density tape including J/B."""
    # Keep the audited allowance for small operators. A model with
    # many narrow sectors can fit the same feature dimensions but
    # require a larger angular basis and many more radial derivatives.
    fixed, row = 48 << 20, 128 << 10
    if plans:
        fixed = max(fixed, max(t.probe_bytes for t in plans))
        radial = 24 * sum(t.channels * len(t.paths) for t in plans)
        row = max(row, radial + max(t.path_bytes for t in plans))
    return fixed + edges * row


def omitted(width, tile):
    """Pairs skipped by the triangular serial Gram, including a short last tile."""
    rows = width // tile
    return rows * tile * width - tile**2 * rows * (rows + 1) // 2


def amortized(p, batch, tile):
    """Pay for inactive tangents and the additional half of cross tiles."""
    calls = (p.n + batch - 1) // batch
    if calls == p.n:
        return False
    overhead = 0
    for counts in p.counts[1:]:
        width = max(counts)
        overhead += sum((width - w) * (ROW_COST + width + w) + omitted(w, tile) for w in counts)
    return overhead < (p.n - calls) * SITE_COST


def panels(p, tile, available, *, message_width=5120, history_width=640, density=_DEFAULT_DENSITY):
    """Independent packet and factor batches, including the tiled Gram."""
    # The base forecast assumes compact rows. Retain *padded* up and skip
    # features, two address tables, the edge permutation and a raw J/D
    # packet with its largest receiver gather. The latter is only needed
    # if messages are streamed, but always reserve it for the work test.
    n = p.n
    w1, w = (max(p.counts[k]) for k in (1, 2))
    links = int(np.asarray(p.counts[1])[p.src].sum())
    if max(n * w, len(p.src), links) >= 2**31:
        raise Unsupported("padded CUDA receiver index")
    history = n * w1 * 24 * history_width + 32 * n * w + 48 * len(p.src)
    message = 24 * (w * (message_width + 1) + p.degree * message_width)
    # Per receiver, include feature derivatives, the packed polynomial
    # operator and elemental products as well as a slab of ordered blocks.
    factors = 24 * w * density.factor_width + density.factor_bytes + 72 * w * min(tile, w)
    rows = _PANEL_BYTES // (24 * message_width)
    remaining = available - history
    batch = min(n, max(1, rows // w), remaining // (message + factors))
    if batch < 1:
        raise Unsupported("CUDA site panel workspace")
    capacity = min(max(batch, 2 * rows // w), (remaining - batch * factors) // message)
    packet = n if capacity >= n else capacity // batch * batch
    return batch, packet, history + packet * message + batch * factors


def choose(b, p, budget, info):
    try:
        return prepare(b, p, budget, info, group=None)
    except Unsupported as exc:
        _plan.declined(info, exc)
        return None


def prepare(b, p, budget, info, *, group, shared=True):
    if b.device.type != "cuda" or b.product_layout == "portable" or p.depth != 2 or not len(p.src):
        raise Unsupported("outside the CUDA split range")
    split = mace_edges.Split(mace_edges.layouts(b, p))
    extra = edge_workspace(len(p.src), split.plans)
    available = budget - info["admission_bytes"] - extra
    if available < 0:
        raise Unsupported("CUDA split workspace")
    batch = packet = 0
    receiver = None
    metadata = {
        "edge_derivatives": "torch-cuda",
        "derivative": "angular and radial bond derivatives with signed image transport",
    }
    # A rejected panel does not disqualify the serial derivative split.
    # Explicit private requests still require that the requested packet fit.
    if group is not False:
        tile = info["schedule"]["tile"]
        last = b.model.interactions[-1]
        width = max(s.channels * s.outputs for s in split.plans)
        history = last.linear_up.irreps_out.dim + last.skip_tp.irreps_out.dim
        try:
            candidate, span, charge = panels(
                p,
                tile,
                available,
                message_width=width,
                history_width=history,
                density=Density(**info.get("density_work", {})),
            )
        except Unsupported:
            if group:
                raise
        else:
            if group or amortized(p, candidate, tile):
                batch, packet = candidate, span
    if batch:
        extra += charge
        metadata.update(
            site_batch=batch,
            site_layers=[1, 2],
            site_variant="padded",
            site_panel_rows=packet * max(p.counts[2]),
        )
        # These are just signed integer addresses. Neither this path nor
        # its mixed derivative uses NequIP's scalar angular specialization.
        if shared:
            try:
                links, host, keep = _scatter.workspace(p)
            except Unsupported:
                pass
            else:
                if charge + keep <= available and _plan.host_fits(info, host):
                    receiver = _scatter.tables
                    extra += keep
                    metadata.update(
                        incoming_links=links,
                        receiver_index="dense" if _scatter._dense(p) else "sorted",
                        receiver_host_bytes=host,
                        receiver_workspace_bytes=keep,
                    )
    if info["admission_bytes"] + extra > budget:
        raise Unsupported("CUDA split workspace")
    info.update(
        **metadata, split_workspace_bytes=extra, admission_bytes=info["admission_bytes"] + extra
    )
    return Plan(split, batch, metadata, packet, receiver)


@dataclass
class Plan:
    split: mace_edges.Split
    batch: int
    metadata: dict
    packet: int
    receiver: object

    def build(self, b, crystal, q, types):
        jet = stock.MaceJet(b, crystal, types, q.support, cuda=True, split=self.split)
        s = q.schedule
        if self.batch:
            r, h = _panels.images(
                jet,
                q.support,
                q.operations,
                s.return_bytes,
                types,
                self.batch,
                self.packet,
                s.tile,
                self.receiver,
            )
        else:
            r, h = _omat.images(jet, q.support, q.operations, s.tile, s.return_bytes)
        return jet, r, h
