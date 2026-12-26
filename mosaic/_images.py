"""Scatter ordered Cartesian blocks by the exact difference of two input images."""

import numpy as np
import torch

from .ifc import IFCs


class ImageAccumulator:
    """Exact support box, padded with zeros. No use of minimum images."""

    def __init__(self, plan, device):
        self.plan = plan
        self.device = device
        self.offset = plan.size // 2 * plan.n
        self.stride = plan.size * plan.n
        self.grid = torch.zeros((plan.length, 9), dtype=torch.float64, device=device)
        self.mult = torch.as_tensor(plan.out_mult * plan.n, device=device)

    def add(self, left, right, Y, alpha=1.0):
        L, R = len(left), len(right)
        ix = (left[:, None] + right[None, :]).flatten()
        self.grid.index_add_(
            0, ix, Y.reshape(L, 3, R, 3).transpose(1, 2).reshape(-1, 9).double(), alpha=alpha
        )

    def finish(self, *, quadratic=False):
        """Keep raw ordered blocks unless the caller supplied a quadratic form."""
        p = self.plan
        H = self.grid.view(p.n, p.size, p.n, 3, 3)
        maxima = H.abs().amax((0, 2, 3, 4))
        if not torch.isfinite(maxima).all():
            raise ValueError("nonfinite curvature before image filtering")
        keep = maxima > 0
        keep[p.size // 2] = True
        sel = torch.where(keep | keep.flip(0))[0]
        H = H[:, sel]
        if quadratic:
            H = 0.5 * (H + H.flip(1).permute(2, 1, 0, 4, 3))
        B = H.permute(1, 0, 3, 2, 4).contiguous().view(-1, 3 * p.n, 3 * p.n)
        R = sel.cpu().numpy()[:, None] // p.out_mult % p.out_dims - p.ranges
        if not np.array_equal(R, -R[::-1]):
            raise ValueError("image inversion failed")
        return R, B.cpu().numpy()

    def result(
        self,
        crystal,
        metadata,
        energy,
        forces,
        *,
        derivative,
        row_batch=None,
        row_engine="vmap",
        **details,
    ):
        """Finalize a raw ordered table with the common FP64 solver metadata."""
        shifts, blocks = self.finish()
        meta = dict(
            metadata,
            energy_eV=energy,
            dtype="float64",
            plan=self.plan.cost(),
            derivative=derivative,
            **details,
        )
        if row_batch is not None:
            meta.update(row_batch=row_batch, row_engine=row_engine)
        return IFCs(crystal, shifts, blocks, meta, forces)
