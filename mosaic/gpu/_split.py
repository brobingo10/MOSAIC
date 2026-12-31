"""Full-list density MACE with the angular/radial split on CUDA."""

from dataclasses import dataclass

from mosaic import _omat as stock
from mosaic._accelerate import Unsupported, mace_edges

from . import _omat, _panels


def strip(p):
    return (
        2 <= p.n <= 84
        and 3 * p.n <= len(p.src) <= 4 * p.n - 2
        and p.degree <= 4
        and max(p.counts[2]) <= 13
    )


def dense(p):
    return (
        2 <= p.n <= 4
        and 26 <= p.degree <= 50
        and 52 <= len(p.src) <= 184
        and min(p.counts[1]) >= 27
        and 149 <= max(p.counts[2]) <= 281
    )


def choose(b, p, budget, info):
    if p.depth != 2 or p.length > 500000 or not (strip(p) or dense(p)):
        return None
    # The two site contractions have independent species and image maps.
    # Only form a full batched Gram when each panel fits one scheduled tile.
    group = strip(p) and max(p.counts[2]) <= info["schedule"]["tile"]
    try:
        return prepare(b, p, budget, info, group=group)
    except Unsupported:
        return None


def prepare(b, p, budget, info, *, group):
    if (
        b.device.type != "cuda"
        or b.product_layout == "portable"
        or p.depth != 2
        or not 1 <= len(p.src) <= 370
        or p.n > 84
    ):
        raise Unsupported("outside the CUDA split range")
    split = mace_edges.Split(mace_edges.layouts(b, p))
    # In addition to the shared OMAT high water mark, allow for all
    # narrow derivatives, probe coefficients and a complete path's J/B.
    extra = (48 << 20) + len(p.src) * 128 * 1024
    batch = 0
    metadata = {
        "edge_derivatives": "torch-cuda",
        "derivative": "angular and radial bond derivatives with signed image transport",
    }
    if group:
        w = max(p.counts[2])
        if w > 13 or p.degree > 4:
            raise Unsupported("outside grouped CUDA image widths")
        # The persistent padded 5120-channel message and two 512-wide
        # histories coexist with only one batch of site factors. Include
        # derivative products, elemental weights and the full Cartesian Gram.
        batch = min(42, p.n)
        extra += 24 * w * (6400 * p.n + 24576 * batch)
        metadata.update(site_batch=batch, site_layers=[1, 2], site_variant="padded")
    if info["admission_bytes"] + extra > budget:
        raise Unsupported("CUDA split workspace")
    info.update(
        **metadata, split_workspace_bytes=extra, admission_bytes=info["admission_bytes"] + extra
    )
    return Plan(split, batch, metadata)


@dataclass
class Plan:
    split: mace_edges.Split
    batch: int
    metadata: dict

    def build(self, b, crystal, q, types):
        jet = stock.MaceJet(b, crystal, types, q.support, cuda=True, split=self.split)
        s = q.schedule
        if self.batch:
            r, h = _panels.images(jet, q.support, q.operations, s.return_bytes, types, self.batch)
        else:
            r, h = _omat.images(jet, q.support, q.operations, s.tile, s.return_bytes)
        return jet, r, h
