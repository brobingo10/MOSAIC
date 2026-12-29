"""Public spectrum ordering, validation and CPU/CUDA agreement on synthetic inputs."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from mosaic import Crystal, IFCs


def fixture(n):
    """Reciprocal real-space blocks with complex Fourier phases and both mode signs."""
    rng = np.random.default_rng(231)
    crystal = Crystal(5 * np.eye(3), rng.random((n, 3)), [6] * n, np.linspace(12, 13, n))
    center = np.diag(np.linspace(-2, 3, 3 * n))
    side = rng.normal(scale=0.005, size=center.shape)
    return IFCs(crystal, [[-1, 0, 0], [0, 0, 0], [1, 0, 0]], [side.T, center, side])


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class SpectrumChecks(unittest.TestCase):
    def test_one_step_inversion(self):
        from mosaic.gpu import Spectrum

        lo = np.float64(77.36338562986862)
        hi = np.nextafter(lo, np.inf)
        raw = np.array([[-1.0, hi, lo], [-2.0, 0.0, 3.0]])
        h = np.zeros((2, 3, 3), dtype=np.complex128)
        with (
            patch("mosaic.gpu._spectrum._cpu", return_value=raw.copy()),
            Spectrum(mode="numpy") as op,
        ):
            got = op.values(h, [1.0])
        # A close comparison or a square root can conceal this exact inversion.
        np.testing.assert_array_equal(got, np.sort(raw, axis=-1))

    def test_ties_signs_and_short_final_batch(self):
        from mosaic.gpu import Spectrum

        e = np.finfo(np.float64).eps
        raw = np.array(
            [
                [-4.0, -1.0, -1.0 - e, -1.0 - 2 * e, -1.0 - e, 3.0],
                [-2.0, -2.0, 0.0, -0.0, 2.0, 2.0],
                [e, -0.0, 0.0, -e, 1.0 + e, 1.0],
            ]
        )
        expected = np.sort(raw, axis=-1, kind="stable")
        fc = fixture(2)
        q = np.zeros((3, 3))
        with Spectrum(mode="numpy") as op:
            with patch("mosaic.gpu._spectrum._cpu", side_effect=[raw[:2], raw[2:]]):
                got = op.values(fc.hessian(q), fc.crystal.masses, batch=2)
            self.assertEqual(op.last["calls"], 2)
            np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))
            with patch("mosaic.gpu._spectrum._cpu", return_value=raw):
                freq = op.frequencies(fc, q)
            np.testing.assert_array_equal(freq, np.sign(expected) * np.sqrt(abs(expected)))
            np.testing.assert_array_equal(np.signbit(freq), np.signbit(expected))

    def test_ordered_buffer_is_reused(self):
        from mosaic.gpu._spectrum import _checked

        w = np.array([[-1.0, -0.0, 0.0], [1.0, 2.0, 2.0]])
        w.flags.writeable = False
        self.assertIs(_checked(w), w)

    def test_roundoff_limit(self):
        from mosaic.gpu._spectrum import _checked

        for peak in (-64.0, 0.0, 1.0, 64.0):
            low = peak - 8 * np.finfo(np.float64).eps * max(1.0, abs(peak))
            with self.subTest(peak=peak):
                w = np.array([[peak, low]])
                np.testing.assert_array_equal(_checked(w), [[low, peak]])
                with self.assertRaises(ArithmeticError):
                    _checked(np.array([[peak, np.nextafter(low, -np.inf)]]))

    def test_reject_invalid_output(self):
        from mosaic.gpu import Spectrum

        cases = [
            [0.0, 2.0, 1.0],
            [2.0, 1.0, 1e20],  # unrelated scale
            1.0 - np.arange(12) * np.finfo(np.float64).eps,  # accumulated drift
            [0.0, np.nan, 1.0],
            [-np.inf, 0.0, 1.0],
            [0.0, 1.0, np.inf],
        ]
        for row in cases:
            h = np.zeros((1, len(row), len(row)), dtype=np.complex128)
            with (
                self.subTest(row=row),
                patch("mosaic.gpu._spectrum._cpu", return_value=np.array([row])),
                Spectrum(mode="numpy") as op,
                self.assertRaises(ArithmeticError),
            ):
                op.values(h, np.ones(len(row) // 3))
            self.assertIsNone(op.last)

    def test_solver_status(self):
        import torch

        from mosaic.gpu._cusolver import Solver

        # Exercise the real post-call status check without a device or CUDA handles.
        solver = Solver.__new__(Solver)
        solver._args = lambda *args: ()
        solver.eig = lambda *args: 0
        a = torch.zeros((2, 3, 3), dtype=torch.complex128)
        w = torch.zeros((2, 3), dtype=torch.float64)
        scratch = torch.empty(0, dtype=torch.uint8)
        flags = torch.tensor([0, 7], dtype=torch.int32)
        with self.assertRaisesRegex(ArithmeticError, "XsyevBatched status.*7"):
            solver.solve(a, w, scratch, scratch, flags)
        solver.eig = lambda *args: 3
        with self.assertRaisesRegex(RuntimeError, "returned 3"):
            solver.solve(a, w, scratch, scratch, flags)

    def check_solver(self, mode, engine, n):
        from mosaic.gpu import Spectrum

        fc = fixture(n)
        q = np.random.default_rng(37).random((2, 3, 3))
        h = fc.hessian(q.reshape(-1, 3))
        original = h.copy()
        with Spectrum(mode=mode) as op:
            values = op.values(h, fc.crystal.masses, batch=4)
            self.assertEqual(op.last["engine"], engine)
            self.assertEqual(op.last["calls"], 2)
            np.testing.assert_array_equal(h, original)
            self.assertTrue((values[:, 1:] >= values[:, :-1]).all())
            ref = np.linalg.eigvalsh(fc.dynamical_matrix(q.reshape(-1, 3)))
            np.testing.assert_allclose(values, ref, rtol=0, atol=1e-11)
            freq = op.frequencies(fc, q, batch=4)
            self.assertEqual(op.last["engine"], engine)
            np.testing.assert_allclose(freq, fc.frequencies(q), rtol=0, atol=1e-11)
            for bad in (original[0, 0, 1] + 1j, np.nan, np.inf):
                h[0, 0, 1] = bad
                with np.errstate(invalid="ignore"), self.assertRaisesRegex(ValueError, "Hermitian"):
                    op.values(h, fc.crystal.masses)
                self.assertIsNone(op.last)

    def test_numpy(self):
        self.check_solver("numpy", "numpy", 12)

    def test_cuda(self):
        import torch

        if not torch.cuda.is_available() or torch.version.hip:
            self.skipTest("requires NVIDIA CUDA")
        self.check_solver("library", "cusolver", 12)
        self.check_solver("warp", "warp", 2)
