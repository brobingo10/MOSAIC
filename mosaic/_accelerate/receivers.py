"""Signed, nested receiver indexing for padded affine and density lifts.

All previous supports are prefixes of the final support in each receiver's
frame. One integer lookup serves every layer. Neither feature dimensions nor
the contraction acting on a physical incidence enter these maps.
"""

import numpy as np

from . import Unsupported

_HOST = 128 << 20
_LINK_TILE = 1 << 16


def sizes(p):
    """Peak padded rows, active incidences and common host scratch."""
    prev, last = (p.n * max(p.counts[k]) for k in (-2, -1))
    links = int(np.asarray(p.counts[-2], dtype=np.int64)[p.src].sum())
    # Labels, pairs, prefix checks, stable CSR sort and a bounded query tile.
    common = 128 * (prev + last + len(p.src)) + 40 * links + 96 * min(links, _LINK_TILE)
    return prev, last, links, common


def dense(p, limit=_HOST):
    """Compare initializing a dense lookup to sorting and searching unique keys."""
    _, _, links, common = sizes(p)
    return common + 4 * p.n * p.N <= limit and _prefer_dense(p, links)


def _prefer_dense(p, links):
    data = 4 * p.n * p.N
    slots = int(p.total[-1])
    search = 24 * slots + 8 * links * (slots.bit_length() + 2)
    return data <= max(1 << 20, search)


def choice(p, *, cpu=False, limit=_HOST):
    """Choose and price one lookup after charging all simultaneously live scratch."""
    prev, last, links, common = sizes(p)
    e = len(p.src)
    if len(p.counts) < 3 or min(prev, last, e, links) < 1 or max(prev, last, e, links) >= 2**31:
        raise Unsupported("receiver index range")
    # CPU keeps a padded int64 local/edge order, direct indices and pairs.
    # Allow the previous result to stay live until the call returns.
    extra = 2 * (8 * ((p.n + e) * max(p.counts[-2]) + e) + 16 * last) if cpu else 0
    base = common + extra
    use_dense = _prefer_dense(p, links)
    # The cost heuristic can prefer either representation. A user budget
    # may leave room for just one of them.
    for use in (use_dense, not use_dense):
        host = base + (4 * p.n * p.N if use else 24 * p.total[-1])
        if host <= limit:
            return host, use
    raise Unsupported("receiver planning workspace")


def host_bytes(p, *, cpu=False, limit=_HOST):
    return choice(p, cpu=cpu, limit=limit)[0]


def lookup(p, width, labels, sites, rows, use_dense):
    """Map a (receiver, signed sender image) to its final padded row."""
    # A padded row has no signed image. Checking the original label after
    # lookup detects both padding and wrapped aliases of a negative index.
    signed = np.full(p.n * width, p.N, np.int64)
    signed[rows] = labels
    if use_dense:
        table = np.full((p.n, p.N), -1, np.int32)
        table[sites, labels] = rows

        def find(dst, addresses):
            return table[dst, addresses]

    else:
        # Support.decode establishes a signed interval of exactly p.N labels.
        keys = sites * p.N + labels
        order = np.argsort(keys)
        keys = keys[order]
        mapped = rows[order]

        def find(dst, addresses):
            query = dst.astype(np.int64, copy=False) * p.N + addresses
            pos = np.searchsorted(keys, query)
            if np.any(pos >= len(keys)) or not np.array_equal(keys[pos], query):
                raise ValueError("missing receiver label")
            return mapped[pos]

    def slots(dst, addresses):
        result = find(dst, addresses)
        if np.any(result < 0) or not np.array_equal(signed[result], addresses):
            raise ValueError("missing receiver label")
        return result

    return slots


class Index:
    """One build's address book. The caller first admits host_bytes."""

    def __init__(self, p, *, use_dense=None, tile=_LINK_TILE):
        self.p, self.tile = p, tile
        self.width = width = max(p.counts[-1])
        self.labels = labels = np.concatenate(p.orders[-1])
        sites = np.repeat(np.arange(p.n), p.counts[-1])
        rank = np.arange(len(labels)) - p.cuts[-1][sites]
        rows = sites * width + rank
        if not np.array_equal(labels[p.cuts[-1][:-1]], np.arange(p.n)):
            raise ValueError("invalid receiver center")
        for k in range(1, p.depth):
            prefix = rank < np.asarray(p.counts[k])[sites]
            if not np.array_equal(np.concatenate(p.orders[k]), labels[prefix]):
                raise ValueError("non-nested receiver support")
        if use_dense is None:
            use_dense = dense(p)
        self.slots = lookup(p, width, labels, sites, rows, use_dense)
        self.delta = self.slots(p.dst, p.first).astype(np.int64, copy=False) - p.dst * width
        if np.any(self.delta < 0) or np.any(self.delta >= np.asarray(p.counts[1])[p.dst]):
            raise ValueError("invalid direct receiver prefix")
        # left(U) + right(V) indexes the ordered difference V - U.
        atom, shift = p.decode(labels)
        r = shift @ p.out_mult
        pairs = np.zeros((2, p.n * width), np.int64)
        pairs[0, rows] = (atom * p.size + p.size // 2 - r) * p.n
        pairs[1, rows] = r * p.n + atom
        self.pairs = pairs.reshape(2, p.n, width)

    def layer(self, k, *, center_padding):
        """CPU pads with zeros. CUDA needs valid central pairs in empty lanes."""
        p = self.p
        if not 1 <= k <= p.depth:
            raise IndexError("invalid receiver layer")
        counts = np.asarray(p.counts[k])
        width = int(counts.max())
        pairs = self.pairs
        if k < p.depth:
            pairs = pairs[:, :, :width].copy()
        elif center_padding:
            pairs = pairs.copy()
        if center_padding:
            for i, count in enumerate(counts):
                pairs[:, i, count:] = pairs[:, i, :1]
        elif k < p.depth:
            pairs[:, counts[:, None] <= np.arange(width)] = 0
        return width, p.dst * width + self.delta, pairs

    def _links(self, k, width, edge, sizes):
        """Emit all incidences in edge order including repeated destinations."""
        p = self.p
        starts = np.cumsum(sizes) - sizes
        counts = np.asarray(p.counts[k])
        for lo in range(0, len(edge), self.tile):
            span = slice(lo, min(len(edge), lo + self.tile))
            ids = edge[span]
            rank = np.arange(lo, span.stop) - starts[ids]
            src, dst = p.src[ids], p.dst[ids]
            # Sender label U is seen at the receiver as U - S, never U + S.
            old = self.labels[p.cuts[-1][src] + rank]
            row = self.slots(dst, old - p.rr[ids])
            if k < p.depth:
                column = row - dst * self.width
                if np.any(column >= counts[dst]):
                    raise ValueError("missing receiver prefix")
                row = dst * width + column
            yield span, ids, rank, row

    def cpu(self, k):
        """Dense addresses for _edge._local and _pairs, with zero padding."""
        p = self.p
        width, direct, pairs = self.layer(k, center_padding=False)
        old = np.asarray(p.counts[k - 1])
        prev = int(old.max())
        order = np.zeros((p.n + len(p.src), prev), np.int64)
        rank = np.arange(prev)
        order[: p.n] = np.arange(p.n)[:, None] * width + rank
        order[: p.n][rank >= old[:, None]] = 0
        if k > 1:
            sizes = old[p.src]
            edge = np.repeat(np.arange(len(p.src), dtype=np.int32), sizes)
            for _, ids, rank, row in self._links(k, width, edge, sizes):
                order[p.n + ids, rank] = row
        return width, direct, order, pairs

    def incidences(self, k, width):
        """Unpadded physical links for stable CSR, one layer at a time."""
        p = self.p
        prev = max(p.counts[k - 1])
        sizes = np.asarray(p.counts[k - 1])[p.src]
        edge = np.repeat(np.arange(len(p.src), dtype=np.int32), sizes)
        source = np.empty_like(edge)
        target = np.empty_like(edge)
        for span, ids, rank, row in self._links(k, width, edge, sizes):
            source[span] = p.src[ids] * prev + rank
            target[span] = row
        return edge, source, target, (len(p.src), p.n * prev, p.n * width)
