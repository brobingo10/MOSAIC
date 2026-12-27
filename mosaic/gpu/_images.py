"""Real-space image maps and bounded deposition into the v0.6.1 signed grid."""

import numpy as np
import torch

from mosaic._tace.lifted import Accumulator

from ._runtime import current, module, tensors


class Links:
    """Stable CSR of actual incidences. Never trust a device index from a caller."""

    def __init__(self, edge, source, target, sizes, device):
        self.edges, self.inputs, self.count = map(int, sizes)
        if not 0 < min(sizes) or max(sizes) >= 2**31 or not 0 < len(edge) < 2**31:
            raise ValueError("bad image dimensions")
        for values, bound in zip((edge, source, target), sizes, strict=True):
            if (
                values.shape != (len(edge),)
                or values.dtype.kind not in "iu"
                or values.min() < 0
                or values.max() >= bound
            ):
                raise IndexError("missing or out-of-range image link")
        order = np.argsort(target, kind="stable")
        ptr = np.empty(self.count + 1, dtype=np.int32)
        ptr[0] = 0
        np.cumsum(np.bincount(target, minlength=self.count), out=ptr[1:])
        ids = np.empty((len(edge), 3), dtype=np.int32)
        for col, v in enumerate((edge, source, target)):
            ids[:, col] = v[order]
        self.ptr = torch.as_tensor(ptr, device=device)
        self.ids = torch.as_tensor(ids, device=device)


class Images:
    """Nested receiver lists. Keep compact or site-padded tangent storage.

    A padded site still has exactly its own real links. No dummy link feeds
    the first image. At k=1 the elemental sender has zero displacement tangent.
    """

    def __init__(self, p, k, device, *, padded):
        self.width = max(p.counts[k])
        self.n = p.n
        self.grid_length = p.length
        self.device = device
        width = self.width
        cuts = np.arange(p.n + 1) * width if padded else p.cuts[k]
        count = self.count = int(cuts[-1])
        pairs = np.zeros((2, count), np.int64)
        direct = np.empty(len(p.src), np.int64)
        if k > 1:
            sizes = np.asarray(p.counts[k - 1])[p.src]
            ends = np.cumsum(sizes)
            prev = max(p.counts[k - 1])
            total = p.n * prev if padded else p.total[k - 1]
            if max(count, total, len(p.src), int(ends[-1])) >= 2**31:
                raise OverflowError("too many image links")
            target = np.empty(ends[-1], np.int32)
            source = np.empty_like(target)
            rank = np.arange(prev, dtype=np.int32)
        for i, edges in enumerate(p.edges):
            a = cuts[i]
            c = p.counts[k][i]
            pairs[:, a : a + c] = p.pairs(k, i)
            if padded and c < width:
                # Inactive padded rows are zero. Use a valid pair in those lanes.
                pairs[:, a + c : a + width] = pairs[:, a : a + 1]
            pos, mapped = p.gather(k, i)
            direct[edges] = a + pos
            if k > 1:
                for e, idx in zip(edges, mapped, strict=True):
                    j = p.src[e]
                    offset = j * prev if padded else p.cuts[k - 1][j]
                    sl = slice(ends[e] - sizes[e], ends[e])
                    target[sl] = a + idx
                    source[sl] = offset + rank[: sizes[e]]
        center = cuts[p.dst]
        self.pairs = torch.as_tensor(pairs, device=device)
        self.direct = torch.as_tensor(direct, device=device)
        self.center = torch.as_tensor(center, device=device)
        self.links = None
        if k > 1:
            edge = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
            self.links = Links(edge, source, target, (len(p.src), total, count), device)
            self.ends = torch.as_tensor(
                np.stack((pairs[0, direct], pairs[0, center]), 1), device=device
            )

    def add_mixed(self, grid, partial, previous, *, sign=1.0):
        """Contract and deposit B D for both signed endpoints, no link-sized output."""
        links = self.links
        w = previous.size(-1)
        if (
            partial.shape != (links.edges, 3, w)
            or previous.shape != (links.inputs, 3, w)
            or grid.shape != (self.grid_length, 9)
            or not 0 < w < 2**30
            or sign not in (-1, 1)
        ):
            raise ValueError("invalid mixed product")
        tensors(self.device, (torch.float64, (partial, previous, grid)))
        module("images.cu").launch(
            "mixed",
            (len(links.ids), 1, 1),
            (32, 3, 1),
            partial,
            previous,
            links.ids,
            self.ends,
            self.pairs[1],
            grid,
            w,
            float(sign),
        )


class Grid(Accumulator):
    """The quadratic-form convention is mandatory for this private accumulator."""

    def __init__(self, plan, device, *, return_bytes=32 << 20):
        device = current(device)
        super().__init__(plan, device)
        self.return_bytes = return_bytes

    def add(self, left, right, Y, alpha=1.0):
        # Pairs come exclusively from Support.pairs, never from model data.
        if left.ndim == 1:
            left, right, Y = left.unsqueeze(0), right.unsqueeze(0), Y.unsqueeze(0)
        batch, rows, cols = Y.shape
        if (
            left.shape != (batch, rows // 3)
            or right.shape != (batch, cols // 3)
            or rows % 3
            or cols % 3
            or left.stride(1) != 1
            or right.stride(1) != 1
            or Y.stride(2) != 1
            or rows > 65535
            or Y.dtype != torch.float64
            or left.dtype != torch.long
            or right.dtype != torch.long
            or Y.device != self.device
            or left.device != self.device
            or right.device != self.device
            or any(t.is_neg() or t.requires_grad for t in (left, right, Y))
        ):
            raise ValueError("bad Cartesian product tile")
        module("images.cu").launch(
            "scatter",
            ((cols + 127) // 128, rows, batch),
            (128, 1, 1),
            self.grid,
            left,
            right,
            Y,
            rows,
            cols,
            Y.stride(1),
            Y.stride(0),
            left.stride(0),
            right.stride(0),
            float(alpha),
        )

    def finish(self, *, quadratic=True):
        if not quadratic:
            raise ValueError("ordered inputs cannot use a quadratic accumulator")
        p = self.plan
        if p.length * 72 <= min(self.return_bytes, 2 << 20):
            # On tiny grids the reference filter is inexpensive.
            return super().finish(quadratic=True)
        kernel = module("images.cu")
        flags = torch.empty(p.size, dtype=torch.int32, device=self.device)
        kernel.launch("active_slabs", (p.size, 1, 1), (256, 1, 1), self.grid, flags, p.n, p.size)
        mask = flags.cpu().numpy()
        if mask.min() < 0:
            raise ValueError("nonfinite curvature before image filtering")
        mask[p.size // 2] = 1
        selected = np.flatnonzero(mask | mask[::-1])
        shifts = selected[:, None] // p.out_mult % p.out_dims - p.ranges
        if not np.array_equal(shifts, -shifts[::-1]):
            raise ValueError("image inversion failed")
        ids = torch.as_tensor(selected, dtype=torch.int32, device=self.device)
        w = 3 * p.n
        result = np.empty((len(ids), w, w), dtype=np.float64)
        batch = max(1, min(len(ids), self.return_bytes // (8 * w * w)))
        buf = self.grid.new_empty(batch, w, w)
        for lo in range(0, len(ids), batch):
            block = buf[: len(ids) - lo]
            kernel.launch(
                "polarize",
                ((block.numel() + 255) // 256, 1, 1),
                (256, 1, 1),
                self.grid,
                ids[lo:],
                block,
                p.n,
                p.size,
                block.numel(),
            )
            torch.from_numpy(result[lo : lo + len(block)]).copy_(block)
        return shifts, result
