"""Exercise partial final slabs, unused inputs and affine receivers."""

import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class RowBatch(unittest.TestCase):
    def test_both_directions(self):
        import torch

        from mosaic._response import _batched_contract, _contract

        def result(batch, propagate, kind):
            u = torch.zeros(7, 3, requires_grad=True, dtype=torch.float64)
            x = u.flatten()
            a = x.new_tensor([2.0, -1.5])
            if kind == "affine":
                y = torch.stack([x.sum(), x[8] - x[10]])
            elif kind == "constant":
                y = x.new_ones(2)
            else:
                y = torch.stack([(x + 1).square().sum(), (x[3] - x[-1]).cos()])

            class Capture:
                def __init__(self):
                    self.rows = []

                def add(self, i, j, z):
                    self.rows.append(z)

            rec = Capture()
            args = y, u, a, (np.arange(7), np.arange(7)), rec, 3
            if batch is None:
                t = _contract(*args, propagate=propagate)
            else:
                t = _batched_contract(*args, propagate=propagate, row_batch=batch)
                self.assertLessEqual(max(map(len, rec.rows)), 3 * min(batch, 3))
            return torch.cat(rec.rows), t

        for propagate in (True, False):
            for kind in ("constant", "affine", "nonlinear"):
                target = result(None, propagate, kind)
                for batch in (1, 2, 3, 16):
                    actual = result(batch, propagate, kind)
                    torch.testing.assert_close(actual, target, rtol=0, atol=1e-13)

    def test_invalid(self):
        from mosaic._trained import TrainedBackend

        for value in (False, 0, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "row_batch"):
                TrainedBackend(None, device="cpu", tile=256, row_batch=value)
