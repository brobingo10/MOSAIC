"""Signed image transport, exact stored covariance and the two complete MACE tables."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class SignedContractions(unittest.TestCase):
    def setUp(self):
        from mosaic._accelerate import cpu

        if cpu.library() is None:
            self.skipTest("optional CPU contractions unavailable")

    def test_physical_links_are_all_counted(self):
        import torch

        from mosaic._accelerate import cpu
        from mosaic._accelerate.mace_edges import Layout

        gen = torch.Generator().manual_seed(104)

        def draw(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=gen)

        layout = Layout(4, 9, 128, ((0, 1, 0, 1), (1, 4, 1, 4), (1, 4, 4, 9)))
        x = draw(5, 3, 4, 128)
        kernels = draw(4, 4, 9)
        weights = draw(4, 384)
        edges = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 2, 0], [2, 1, 2], [0, 2, 2], [3, 4, 3]])
        msg = draw(4, 3, 9 * 128)
        reference = msg.clone()
        for e, i, j in edges.tolist():
            for p, (u, U, v, V) in enumerate(layout.paths):
                y = x[i, :, u:U].mT @ kernels[e, u:U, v:V]
                reference[j, :, 128 * v : 128 * V] += (
                    y * weights[e, p * 128 : (p + 1) * 128, None]
                ).flatten(1)
        cpu.links(layout, x, kernels, weights, edges, msg)
        torch.testing.assert_close(msg, reference, atol=1e-12, rtol=0)
        for bad in (
            edges.flip(0),
            edges + torch.tensor([0, 1, 0]),
            edges + torch.tensor([-1, 0, 0]),
        ):
            before = msg.clone()
            with self.assertRaises(ArithmeticError):
                cpu.links(layout, x, kernels, weights, bad, msg)
            torch.testing.assert_close(msg, before, rtol=0, atol=0)

    def test_repeated_occurrences_and_small_nonzeros(self):
        import torch

        from mosaic import _omat
        from mosaic._accelerate import cpu
        from mosaic._accelerate.mace_joint import Polynomial, monomials

        gen = torch.Generator().manual_seed(48)

        def draw(*s):
            return torch.randn(*s, generator=gen, dtype=torch.double)

        u = [None, draw(16, 2), draw(16, 16, 3), torch.zeros(16, 16, 16, 2, dtype=torch.double)]
        u[3][0, 0, 0, 0] = 0.5
        u[3][2, 1, 1, 1] = 1.0
        u[3][1, 1, 2, 1] = -0.3
        u[3][7, 3, 2, 0] = 1.0e-40
        rules, coeff = monomials(u[3], 3)
        self.assertEqual(rules.tolist(), [[0, 0, 0, 0], [0, 1, 1, 2], [0, 2, 3, 7]])
        self.assertEqual(float(coeff[2, 0]), 1.0e-40)
        op = SimpleNamespace(
            correlation=3,
            U_tensors=lambda k: u[k],
            weights=[draw(2, 3, 128), draw(2, 2, 128)],
            weights_max=draw(2, 2, 128),
        )
        x = draw(3, 128, 16)
        attrs = torch.eye(2, dtype=x.dtype)[[1, 0, 1]]
        result = Polynomial(op).coefficients(x, attrs)
        ref = _omat.Factored(op).coefficients(x, attrs)
        for got, want in zip(result, ref, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=2e-12)
        with self.assertRaises(ArithmeticError):
            cpu.monomials(
                x.mT.contiguous(),
                draw(2, 1, 128),
                torch.tensor([[0, 0, 16, -1]]),
                torch.tensor([1, 0, 1]),
                1,
            )

    def test_diagonal_lift_with_signed_offsets(self):
        import torch

        from mosaic._accelerate import cpu

        # The off-diagonal pair moves by the target shift minus the source shift.
        pi = torch.tensor([[0, 1]])
        shift = torch.tensor([[[0, 0, 0], [-1, 0, 0]]])
        W = torch.diag(torch.tensor([-1, 1, 1]))[None]
        signs = torch.tensor([[-1.0, 1.0, 1.0]], dtype=torch.double)
        grid = torch.zeros(2 * 3 * 2, 9, dtype=torch.double)
        grid[3] = torch.arange(9, dtype=grid.dtype)
        expected = grid.clone()
        expected[1] = (signs.T * signs).flatten() * expected[3]
        cpu.lift(grid, torch.tensor([3, 1, 1]), pi, shift, W, signs)
        torch.testing.assert_close(grid, expected, rtol=0, atol=0)
        with self.assertRaises(ArithmeticError):
            cpu.lift(grid, torch.tensor([3, 1, 1]), pi * 0, shift, W, signs)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_MACE") == "1", "opt in to MACE-OMAT")
class SignedMACE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from mosaic import load_backend
        from mosaic._accelerate import cpu

        if not cpu.library() or torch.get_num_threads() != 1:
            raise unittest.SkipTest("requires optional kernels and one CPU thread")
        cls.net = load_backend("mace", tile=7)

    def test_both_tables_against_direct_supercell(self):
        from ase import Atoms

        from mosaic import calculate, validate
        from mosaic._accelerate import mace_symmetry as sym

        a = Atoms("Cu", cell=[4.25, 14.0, 15.0], pbc=True)
        for method in (sym.SIGNED, sym.REDUCE):
            with (
                self.subTest(method=method),
                patch.object(sym, "prefer", lambda p, method=method: method),
            ):
                fc = calculate(a, self.net)
                self.assertEqual(fc.metadata["symmetry_method"], method)
                self.assertNotIn("edge_derivatives", fc.metadata)
                self.assertEqual(fc.metadata["orbit_edges"], 1)
                ref = validate(fc, self.net, method="direct")
                self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1e-8)

    def test_wrap_species_and_displacement(self):
        from ase import Atoms

        from mosaic import calculate, plan
        from mosaic._accelerate import mace_symmetry as sym

        cell = (1 - np.eye(3)) * 4.5
        a = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [2.25] * 3], cell=cell, pbc=True)
        a.positions[1] += cell[0] - cell[1]
        a.set_cell([[1, 1, 0], [0, 1, 0], [0, 0, 1]] @ cell)
        original = calculate(a, self.net)
        with patch.object(sym, "prefer", lambda p: sym.REDUCE):
            fc = calculate(a, self.net)
            self.assertEqual(fc.metadata["group"], 8)
            self.assertEqual(fc.metadata["orbit_sites"], 1)
            np.testing.assert_array_equal(original.R, fc.R)
            np.testing.assert_allclose(original.B, fc.B, atol=1.0e-10, rtol=0)
            a.numbers[1] = 6
            self.assertEqual(plan(a, self.net)["orbit_sites"], 2)
            a.positions[1] = np.nextafter(a.positions[1], np.inf)
            info = plan(a, self.net)
            self.assertEqual(info["engine"], "omat")
            self.assertEqual(info["acceleration_status"], "fallback")
            self.assertNotIn("symmetry_method", info)

    def test_forbidden_character_is_rejected_without_tolerance(self):
        from mosaic._accelerate import Unsupported, certify, mace_symmetry

        model = self.net.model
        tensors = list(certify.stored_couplings(model))
        idx = next(i for i, (n, *_) in enumerate(tensors) if n.endswith(".0.U_matrix_1"))
        name, u, orders = tensors[idx]
        damaged = u.copy()
        damaged[1, 0] = 1.0e-35
        tensors[idx] = (name, damaged, orders)
        with (
            patch.object(certify, "stored_couplings", lambda m: tensors),
            self.assertRaisesRegex(Unsupported, "signed action forbidden"),
        ):
            mace_symmetry.covariance(model)

    def test_signed_readout_requires_pointwise_curvature(self):
        from mosaic._accelerate import Unsupported, mace_symmetry

        model = self.net.model
        nonlinearity = model.readouts[-1].non_linearity.acts[0]
        with (
            patch.object(nonlinearity, "f", lambda t: t - t.mean(dim=-1, keepdim=True)),
            self.assertRaisesRegex(Unsupported, "activation"),
        ):
            mace_symmetry.covariance(model)
        self.assertIsNotNone(mace_symmetry.covariance(model))

    def test_adjacent_multiplicities_preserve_the_action(self):
        from mosaic._accelerate import Unsupported, mace_symmetry

        model = self.net.model
        block = model.interactions[1]
        paths = block.conv_tp.irreps_out
        # A fresh fit can keep adjacent paths separate in the input of
        # the next linear layer. Combining adjacent copies is lossless.
        expected = mace_symmetry.covariance(model)
        with patch.object(block.linear, "irreps_in", paths):
            self.assertEqual(mace_symmetry.covariance(model), expected)
        with (
            patch.object(block.linear, "irreps_in", paths[::-1]),
            self.assertRaisesRegex(Unsupported, "signed MACE product"),
        ):
            mace_symmetry.covariance(model)
