"""Checked receiver lists for padded CUDA contractions."""

from functools import partial

import numpy as np
import torch

from mosaic._accelerate import Unsupported, receivers
from mosaic._accelerate.receivers import sizes as _sizes

from . import _plan
from ._angular import AngularPlan
from ._images import Images, Links

_HOST = receivers._HOST
_LINK_TILE = receivers._LINK_TILE


def choose(b, p, ops, s, budget, info):
    """Amortize shared prefix planning over the physical first shell."""
    if p.depth < 2 or p.total[1] < 32:
        return None
    try:
        return prepare(b, p, ops, s, budget, info)
    except Unsupported as exc:
        _plan.declined(info, exc, method="scatter")
        return None


def _dense(p):
    return receivers.dense(p, _HOST)


def prepare(b, p, ops, s, budget, info):
    from ._affine import Layer

    # A prepared Layer proves center-first additive transport with a zero
    # tangent on padded inputs. Projection, normalization and skip remain
    # private to that layer. Both Bound.add kernels use global CSR rows.
    if (
        b.device.type != "cuda"
        or p.depth < 2
        or len(ops) != p.depth
        or not all(isinstance(op, Layer) for op in ops)
        or s.angular_rows < 1
    ):
        raise Unsupported("outside the padded affine receiver layout")
    for op in ops[1:]:
        angular = op.angular
        if not isinstance(angular, AngularPlan) or (
            not angular.scalar and not len(getattr(angular, "work", ()))
        ):
            raise Unsupported("incomplete angular transport")
    links, host, extra, use_dense, build = plan(p, info)
    if info["admission_bytes"] + extra > budget:
        raise Unsupported("receiver scatter workspace")
    info.update(
        fused_scatter="cuda-receiver-lists",
        receiver_workspace_bytes=extra,
        receiver_host_bytes=host,
        receiver_index="dense" if use_dense else "sorted",
        incoming_links=links,
        admission_bytes=info["admission_bytes"] + extra,
    )
    return build


def workspace(p):
    return plan(p, {})[:3]


def plan(p, info):
    """Base schedule charges one CSR and one layer's pairs and direct map."""
    prev, _, links, _ = _sizes(p)
    limit = _HOST
    if "host_limit_bytes" in info:
        limit = min(limit, info["host_limit_bytes"] - info["host_table_bytes"])
    host, use_dense = receivers.choice(p, limit=limit)
    build = tables if use_dense == _dense(p) else partial(tables, use_dense=use_dense)
    # Allow a second map at depth two and the mixed product endpoints.
    # Deeper stacks materialize only the requested layer's device arrays.
    extra = (4 << 20) + 16 * prev + 48 * len(p.src)
    return links, host, extra, use_dense, build


def _index(p, use_dense=None):
    if use_dense is None:
        use_dense = _dense(p)
    return receivers.Index(p, use_dense=use_dense, tile=_LINK_TILE)


def tables(p, device, *, use_dense=None):
    index = _index(p, use_dense)
    if p.depth == 2:
        return tuple(Receivers(p, device, index=index, k=k) for k in (1, 2))
    return _Layers(index, device)


class _Layers:
    def __init__(self, index, device):
        self.index, self.device = index, device

    def __getitem__(self, layer):
        return Receivers(self.index.p, self.device, index=self.index, k=layer + 1)


def _lookup(p, width, labels, sites, rows):
    return receivers.lookup(p, width, labels, sites, rows, _dense(p))


class Receivers(Images):
    """Upload one layer or the two-layer pair used by density panels."""

    def __init__(self, p, device, *, index, k):
        self.n, self.device, self.grid_length = p.n, device, p.length
        width, direct, pairs = index.layer(k, center_padding=True)
        self.width, self.count = width, p.n * width
        pairs = pairs.reshape(2, -1)
        center = p.dst * width
        self.pairs = torch.as_tensor(pairs, device=device)
        self.direct = torch.as_tensor(direct, dtype=torch.long, device=device)
        self.center = torch.as_tensor(center, dtype=torch.long, device=device)
        self.links = None
        if k > 1:
            self.links = Links(*index.incidences(k, width), device)
            self.ends = torch.as_tensor(
                np.stack((pairs[0, direct], pairs[0, center]), 1), device=device
            )
