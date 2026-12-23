"""Independent checks of packed complex waves and batched Cartesian rows."""

import importlib.util
import unittest

import numpy as np

from mosaic import Crystal, IFCs, load_backend
from mosaic.cli import _model_options, _parser


class PackedPhase(unittest.TestCase):
    def test_phase_and_mass(self):
        cell = np.array([[1.0, 0.3, 0.0], [0.1, 1.7, -0.11], [0.0, 0.2, 1.1]])
        frac = np.array([[0.14, 0.6, -0.4], [-0.21, 0.3, 0.45]])
        c = Crystal(cell, frac @ cell, [1, 6], [1.1, 12.0])
        shifts = np.array([[3, -2, 1], [0, 0, 0], [-3, 2, -1]])
        b = np.arange(36, dtype=float).reshape(6, 6) / 17
        h = np.array([b, b.T + b, b.T.copy()])
        h[-1, 3, 1] += 1e-9  # Legal residual. Averaging the pair would lose it.
        fc = IFCs(c, shifts, h)
        points = np.array(
            [[0.0, 0.0, 0.0], [1e-13, -0.2, 0.3], [2.4, -1.1, np.sqrt(2) / 7], [0.25, 0.375, 0.91]]
        )
        original = fc.B.copy()
        expected = np.zeros((4, 6, 6), dtype=complex)
        for t, point in enumerate(points):
            for r, coeff in zip(shifts, h, strict=True):
                expected[t] += np.exp(2j * np.pi * sum(point * r)) * coeff
        for gauge in ["cell", "position"]:
            target = expected.copy()
            if gauge == "position":
                for i, j in np.ndindex(6, 6):
                    target[:, i, j] *= np.exp(2j * np.pi * (points @ (frac[j // 3] - frac[i // 3])))
            q = points.reshape(2, 2, 3)
            np.testing.assert_allclose(
                fc.hessian(q, gauge=gauge), target.reshape(2, 2, 6, 6), rtol=0, atol=2e-13
            )
            m = np.repeat(c.masses, 3)
            d = target * (15.633302**2) / np.sqrt(np.outer(m, m))
            np.testing.assert_allclose(
                fc.dynamical_matrix(points, gauge=gauge), d, rtol=0, atol=6e-11
            )
            np.testing.assert_allclose(
                fc.hessian(points[2], gauge=gauge), target[2], rtol=0, atol=2e-13
            )
        np.testing.assert_array_equal(fc.B, original)

    def test_arguments(self):
        args = _parser().parse_args(
            ["build", "in.xyz", "out.npz", "--backend", "nequip", "--row-batch", "4"]
        )
        self.assertEqual(_model_options(args)["row_batch"], 4)
        with self.assertRaisesRegex(ValueError, "row_batch"):
            load_backend("tace", row_batch=1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class ExactRows(unittest.TestCase):
    def test_cross_terms(self):
        import torch

        from mosaic._response import _batched_contract
        from mosaic._trained import TrainedBackend

        with self.assertRaisesRegex(ValueError, "CPU"):
            TrainedBackend(None, device="cuda", tile=3, row_batch=2)
        # Known Hessian and Jacobian of [v.w, (v.z)^2 + v.w].
        w = torch.arange(15, dtype=torch.double) / 4
        z = w.flip(0) - 1
        a = torch.tensor([1.0, -3.0], dtype=torch.double)
        for propagate in [True, False]:
            u = torch.zeros(5, 3, dtype=torch.double, requires_grad=True)
            v = u.flatten()
            y = torch.stack((v @ w, (v @ z) ** 2 + v @ w))
            rows = []

            class Capture:
                def add(self, left, right, curvature, rows=rows):
                    rows.append(curvature.reshape(len(left) * 3, len(right) * 3))

            t = _batched_contract(
                y,
                u,
                a,
                (np.arange(5), np.arange(5)),
                Capture(),
                3,
                propagate=propagate,
                row_batch=2,
            )
            self.assertEqual([len(x) for x in rows], [6, 6, 3])
            torch.testing.assert_close(torch.cat(rows), -6 * torch.outer(z, z), rtol=0, atol=0)
            if propagate:
                torch.testing.assert_close(t, torch.stack((w, w), dim=1), rtol=0, atol=0)
            else:
                self.assertIsNone(t)
