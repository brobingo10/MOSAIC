"""Fused scalar scatter on padded, overlapping receiver image lists."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("e3nn"), "requires e3nn")
class ReceiverMap(unittest.TestCase):
    def test_learned_attributes_and_multiple_input_paths(self):
        import torch
        from e3nn import o3

        from mosaic._accelerate.nequip_cpu import fixed_skip
        from mosaic._trained import default_dtype

        with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
            torch.random.default_generator.manual_seed(544)
            # Two scalar paths share an output. A vector path has three
            # physical components and the l=2 sector has no inputs.
            sc = o3.FullyConnectedTensorProduct("3x0e + 2x1o + 4x0e", "5x0e", "2x0e + 3x1o + 1x2e")
            attrs = torch.randn(5, 5)
            action = fixed_skip(sc, attrs)
            for rows in (1, 21):
                x = torch.randn(5, rows, sc.irreps_in1.dim)
                expected = sc(x, attrs[:, None, :])
                torch.testing.assert_close(action(x), expected, atol=1e-12, rtol=0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class Scatter(unittest.TestCase):
    def setUp(self):
        import torch

        from mosaic._accelerate import cpu

        if cpu.library() is None:
            self.skipTest("optional CPU contractions unavailable")
        gen = torch.Generator().manual_seed(45009)
        n, e, m = 4, 7, 5
        self.slots = 17

        def two(*shape):
            return torch.randn(2, *shape, generator=gen, dtype=torch.float64)[1]

        self.raw = two(n, 3 * m, 320), two(e, 128), two(e, 3, 64)
        self.src = torch.tensor([2, 0, 1, 3, 2, 1, 0])
        self.dst = torch.randint(0, self.slots - 1, (e, m), generator=gen)
        self.dst[0] = 0

    def test_full_signed_scatter(self):
        import torch

        from mosaic._accelerate import cpu, nequip_cpu

        u, s, v = self.raw
        # Gather with repeats and a permanently unused output. Compute each
        # angular contraction separately before accumulating in edge order.
        y = u[self.src]
        vectors = y[:, :, 128:].reshape(len(y), -1, 64, 3)
        values = torch.cat(
            (y[:, :, :128] * s[:, None], torch.einsum("erci,eic->erc", vectors, v)), 2
        )
        out = u.new_zeros(self.slots, 3, 192)
        out.index_add_(0, self.dst.flatten(), values.reshape(-1, 3, 192))
        actual = cpu.scatter(u, s, v, self.src, self.dst, self.slots)
        torch.testing.assert_close(actual, out, atol=2e-13, rtol=0)
        self.assertFalse(actual[-1].any())
        a = s.new_ones(len(s), 1, 1)
        kernel = SimpleNamespace(kernels=(a, v[:, :, :1]), weights=torch.cat((s, s[:, 64:]), 1))
        from_packed = nequip_cpu.accumulate(kernel, u, self.src, self.dst, self.slots)
        unpacked = cpu.scatter(u, s, v[:, :, :1] * s[:, None, 64:], self.src, self.dst, self.slots)
        torch.testing.assert_close(from_packed, unpacked, atol=2e-13, rtol=0)

    def test_reject_bad_buffers_and_indices(self):
        from mosaic._accelerate import cpu

        u, s, v = self.raw
        for bad in (-1, len(u)):
            wrong = self.src.clone()
            wrong[-1] = bad
            with self.assertRaises(ArithmeticError):
                cpu.scatter(u, s, v, wrong, self.dst, self.slots)
        for bad in (-1, self.slots):
            wrong = self.dst.clone()
            wrong[0, 0] = bad
            with self.assertRaises(ArithmeticError):
                cpu.scatter(u, s, v, self.src, wrong, self.slots)
        for x in (u[:, ::2], u.float(), u.detach().requires_grad_(), u[..., :319]):
            with self.assertRaises(ValueError):
                cpu.scatter(x, s, v, self.src, self.dst, self.slots)
        with self.assertRaises(ValueError):
            cpu.scatter(u, s, v, self.src.int(), self.dst, self.slots)
        s[0, 0] = float("inf")
        with self.assertRaises(ArithmeticError):
            cpu.scatter(u, s, v, self.src, self.dst, self.slots)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_NEQUIP") == "1", "opt in to NequIP-S")
class RealNequIP(unittest.TestCase):
    def test_eligibility_requires_the_exact_instructions(self):
        from pathlib import Path

        from ase.io import read

        from mosaic import Crystal, load_backend
        from mosaic._accelerate import nequip_cpu

        a = read(Path(__file__).resolve().parents[1] / "examples/la.extxyz")
        net = load_backend("nequip", device="cpu")
        p, _ = net._support(Crystal.from_ase(a))
        steps = net._message_steps()
        tp = steps[1].conv.tp_scatter.tp
        with (
            patch.object(nequip_cpu, "prefer", lambda p: True),
            patch("torch.get_num_threads", return_value=1),
            patch("mosaic._accelerate.cpu.library", return_value=object()),
        ):
            self.assertTrue(nequip_cpu.eligible(steps, p))
            self.assertFalse(nequip_cpu.eligible(steps[:1], p))
            with patch.object(tp, "instructions", tp.instructions[::-1]):
                self.assertFalse(nequip_cpu.eligible(steps, p))
            with patch.object(tp, "shared_weights", True):
                self.assertFalse(nequip_cpu.eligible(steps, p))
            with patch.object(steps[1].conv, "sc", None):
                self.assertFalse(nequip_cpu.eligible(steps, p))

    def test_smaller_case_keeps_the_joint_engine(self):
        from ase import Atoms

        from mosaic import load_backend, plan

        a = Atoms(
            "CuSiAl",
            positions=[[0, 0, 0], [2.4, 0.15, 0.08], [5.1, 0.45, -0.19]],
            cell=[10.2, 13.0, 14.0],
            pbc=True,
        )
        info = plan(a, load_backend("nequip", device="cpu"))
        self.assertEqual(info["engine"], "joint")
        self.assertNotIn("fused_scatter", info)

    def test_fused_matches_native_and_unsupported_falls_back(self):
        from pathlib import Path

        import torch
        from ase.io import read

        from mosaic import calculate, load_backend, validate
        from mosaic._accelerate import cpu, nequip_cpu

        a = read(Path(__file__).resolve().parents[1] / "examples/la.extxyz")
        net = load_backend("nequip")
        original = calculate(a, load_backend("nequip", acceleration="joint"))
        with (
            patch.object(cpu, "library", return_value=None),
            patch.object(nequip_cpu, "prefer", lambda p: True),
        ):
            disabled = calculate(a, net)
        self.assertEqual(disabled.metadata["engine"], "joint")
        self.assertNotIn("fused_scatter", disabled.metadata)
        np.testing.assert_array_equal(original.B, disabled.B)
        if cpu.library() is None or torch.get_num_threads() != 1:
            return
        with patch.object(nequip_cpu, "prefer", lambda p: True):
            fused = calculate(a, net)
        self.assertTrue(fused.metadata["fused_scatter"])
        self.assertEqual(fused.metadata["engine"], "packed")
        self.assertEqual(original.metadata["versions"], fused.metadata["versions"])
        np.testing.assert_array_equal(original.R, fused.R)
        np.testing.assert_allclose(original.B, fused.B, atol=1e-10, rtol=0)
        result = validate(fused, net, method="direct")
        self.assertLess(result["max_abs"]["image_blocks_eV_A2"], 1e-8)
