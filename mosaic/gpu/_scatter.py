"""Exact two-step NequIP receiver lists for the scalar CUDA contraction."""

from types import SimpleNamespace

import numpy as np
import torch

from mosaic._accelerate import Unsupported

from ._images import Images, Links


def choose(b, p, ops, s, budget, info):
    """Only replace the map builder in the measured scalar transport range."""
    if (
        p.depth != 2
        or p.n not in (7, 8)
        or len(p.src) < 96
        or p.degree < 15
        or max(p.counts[2]) < 76
    ):
        return None
    try:
        return prepare(b, p, ops, s, budget, info)
    except Unsupported:
        return None


def prepare(b, p, ops, s, budget, info):
    if (
        b.name != "nequip"
        or b.device.type != "cuda"
        or len(ops) != 2
        or p.depth != 2
        or not ops[1].angular.scalar
        or not 4 <= p.n <= 8
        or not 4 * p.n <= len(p.src) <= 336
        or p.degree > 42
        or max(p.counts[2]) > 249
        or p.N > 65536
        or max(p.counts[2]) * p.n > s.angular_rows
    ):
        raise Unsupported("outside the complete scalar receiver layout")
    # The release already prices the full padded tangent packet and links.
    # Both layers share the planning pass. Price simultaneous index arrays.
    extra = (4 << 20) + 8 * (p.total[2] + 2 * len(p.src))
    if info["admission_bytes"] + extra > budget:
        raise Unsupported("receiver scatter workspace")
    info.update(
        fused_scatter="cuda-receiver-lists",
        receiver_workspace_bytes=extra,
        admission_bytes=info["admission_bytes"] + extra,
    )
    return tables


def tables(p, device):
    second = Receivers(p, device)
    return second.first, second


class Receivers(Images):
    """Assemble all translations in one lookup, preserving the CSR row order."""

    def __init__(self, p, device):
        self.n, self.device, self.grid_length = p.n, device, p.length
        n, e, w = p.n, len(p.src), max(p.counts[2])
        self.width, self.count = w, n * w
        prev = max(p.counts[1])
        lookup = np.full((n, p.N), -1, np.int32)
        pairs = np.empty((2, n, w), np.int64)
        labels = np.empty((n, w), np.int64)
        for i, row in enumerate(p.orders[2]):
            c = len(row)
            lookup[i, row] = i * w + np.arange(c)
            labels[i, :c] = row
            labels[i, c:] = row[0]
            pairs[:, i, :c] = p.pairs(2, i)
            pairs[:, i, c:] = pairs[:, i, :1]

        def slots(dst, addresses):
            result = lookup[dst, addresses]
            if result.min() < 0 or not np.array_equal(labels.ravel()[result], addresses):
                raise ValueError("missing scalar receiver label")
            return result

        # Each incidence represents one real sender row at the edge's
        # relative image. The input stride includes padding, the counts do not.
        sizes = np.asarray(p.counts[1])[p.src]
        edge = np.repeat(np.arange(e, dtype=np.int32), sizes)
        rank = np.arange(len(edge)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        j = p.src[edge]
        old = np.concatenate(p.orders[1])[p.cuts[1][j] + rank]
        target = slots(p.dst[edge], old - p.rr[edge])
        self.links = Links(edge, j * prev + rank, target, (e, n * prev, n * w), device)
        center = p.dst * w
        direct = slots(p.dst, p.first)
        # Support grows by appending rows. The first-layer derivative and
        # the skip use exactly this prefix in each receiver's own stride.
        first_pairs = pairs[:, :, :prev].copy()
        for i, row in enumerate(p.orders[1]):
            first_pairs[:, i, len(row) :] = first_pairs[:, i, :1]
        delta = direct - center
        if np.any(delta < 0) or np.any(delta >= np.asarray(p.counts[1])[p.dst]):
            raise ValueError("invalid direct receiver prefix")
        self.first = SimpleNamespace(
            n=n,
            width=prev,
            pairs=torch.as_tensor(first_pairs.reshape(2, -1), device=device),
            center=torch.as_tensor(p.dst * prev, device=device, dtype=torch.long),
            direct=torch.as_tensor(p.dst * prev + delta, device=device, dtype=torch.long),
        )
        pairs = pairs.reshape(2, n * w)
        self.pairs = torch.as_tensor(pairs, device=device)
        self.ends = torch.as_tensor(
            np.stack((pairs[0, direct], pairs[0, center]), 1), device=device
        )
        self.direct = torch.as_tensor(direct, dtype=torch.long, device=device)
        self.center = torch.as_tensor(center, dtype=torch.long, device=device)
