"""Signed GPU maps, every magnetic coupling and the two full MACE programs."""

import os
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_CUDA") == os.getenv("MOSAIC_TEST_MACE") == "1",
    "opt in to MACE-OMAT on CUDA",
)
class SignedCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mosaic

        cls.net = mosaic.load_backend("mace", device="cuda:0", tile=17)

    def test_coupling_certificate_uses_stored_values(self):
        from mosaic._accelerate import Unsupported, certify, mace_symmetry
        from mosaic.gpu import _signed

        model = self.net.model
        mace_symmetry.covariance(model, verify=_signed.verify)
        tensors = list(certify.coupling_buffers(model))
        idx = next(i for i, (n, *_) in enumerate(tensors) if n.endswith(".0.U_matrix_1"))
        name, u, orders = tensors[idx]
        for value in (1e-35, float.fromhex("0x1p-1074"), float("nan")):
            damaged = u.clone()
            damaged[1, 0] = value
            tensors[idx] = name, damaged, orders
            with (
                patch.object(certify, "coupling_buffers", lambda m: iter(tensors)),
                self.assertRaisesRegex(Unsupported, "signed action forbidden"),
            ):
                mace_symmetry.covariance(model, verify=_signed.verify)

    def test_reduced_polynomial_all_orders(self):
        import torch

        from mosaic import _omat
        from mosaic.gpu import _signed

        dev = self.net.device
        generator = torch.Generator(device=dev).manual_seed(119)
        x = torch.randn(3, 128, 16, generator=generator, device=dev, dtype=torch.float64)
        species = len(self.net.species)
        y = torch.eye(species, device=dev, dtype=torch.float64)[[species - 1, 0, 0]]
        for product in self.net.model.products:
            for op in product.symmetric_contractions.contractions.children():
                wanted = _omat.Factored(op).coefficients(x, y)
                got = _signed.Polynomial(op).coefficients(x, y)
                for a, b in zip(got, wanted, strict=True):
                    self.assertEqual(a.device, dev)
                    torch.testing.assert_close(a, b, atol=1e-10, rtol=0)

    def test_direct_native_energy(self):
        from ase import Atoms

        import mosaic
        from mosaic._accelerate import mace_symmetry as sym
        from mosaic.gpu import _signed

        a = Atoms("Cu", cell=[4.25, 14, 15], pbc=True)
        for method in (sym.SIGNED, sym.REDUCE):
            with (
                self.subTest(method=method),
                patch.object(sym, "prefer", return_value=method),
                patch.object(
                    _signed, "choose", lambda *args, tag=method: _signed.prepare(*args, tag)
                ),
            ):
                fc = mosaic.calculate(a, self.net)
                self.assertEqual(fc.metadata["symmetry_method"], method)
                self.assertEqual(fc.metadata["device"], "cuda:0")
                self.assertEqual(fc.metadata["engine"], "gpu-mace")
                self.assertEqual(fc.metadata["orbit_edges"], 1)
                self.assertNotIn("edge_derivatives", fc.metadata)
                ref = mosaic.validate(fc, self.net, method="direct")
                self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1e-8)

    def test_signed_wrapped_cell_and_lift(self):
        import torch
        from ase import Atoms

        import mosaic
        from mosaic._accelerate import mace_symmetry as sym
        from mosaic._accelerate.symmetry import Group
        from mosaic.gpu import _signed
        from tests._compare import check

        cell = 2.71875 * (1 - np.eye(3))
        x = np.array([[0.0, 0.0, 0.0], [1.359375] * 3])
        x[1] += np.array([-1, 1, 0]) @ cell
        cell[0] += cell[1]
        a = Atoms("Si2", positions=x, cell=cell, pbc=True)
        crystal = mosaic.Crystal.from_ase(a)
        p, _ = self.net._support(crystal)
        g = _signed.SignedGroup(crystal, "signs")
        np.testing.assert_array_equal(g.edge_permutations(p), Group.edge_permutations(g, p))
        q = _signed.prepare(self.net, crystal, p, 2**30, {"admission_bytes": 0}, sym.SIGNED)
        # Challenge the lift with a nonsymmetric matrix on one actual offsite label.
        grid = torch.zeros(p.length, 9, device=self.net.device, dtype=torch.float64)
        left, right = p.pairs(2, 0)
        grid[left[0] + right[-1]] = torch.arange(9, device=grid.device, dtype=grid.dtype)
        got = q.average(grid).cpu()
        expected = grid.cpu()
        g.average_direct(p, expected)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        # A non-diagonal lattice action can send padding outside the box.
        # Split the gather at a boundary inside the support and check that
        # the entire padded box is still examined.
        with patch.object(_signed, "_BLOCKS", 4096):
            torch.testing.assert_close(q.average(grid).cpu(), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ArithmeticError, "outside the signed image box"):
            q.average(torch.ones_like(grid))
        from mosaic.gpu import _split

        with (
            patch.object(_signed, "choose", return_value=None),
            patch.object(_split, "choose", return_value=None),
        ):
            stock = mosaic.calculate(a, self.net)
        for method in (sym.SIGNED, sym.REDUCE):
            with patch.object(
                _signed, "choose", lambda *args, tag=method: _signed.prepare(*args, tag)
            ):
                fc = mosaic.calculate(a, self.net)
                self.assertEqual(fc.metadata["symmetry_method"], method)
                check(stock, fc, mask=False, extended=True)

    def test_automatic_exact_group_and_preflight_fallback(self):
        from ase import Atoms

        import mosaic
        from mosaic._accelerate import Unsupported, mace_symmetry
        from mosaic.gpu import _build, _signed
        from tests._compare import check

        cell = 3.90625 * np.eye(3)
        a = Atoms(
            "SrTiO3",
            scaled_positions=np.vstack([np.zeros(3), np.full(3, 0.5), 0.5 * (1 - np.eye(3))]),
            cell=cell,
            pbc=True,
        )
        auto = mosaic.calculate(a, self.net)
        self.assertEqual(auto.metadata["engine"], "gpu-mace")
        self.assertEqual(auto.metadata["symmetry_method"], mace_symmetry.SIGNED)
        self.assertEqual(auto.metadata["orbit_edges"], 86)
        self.assertNotIn("edge_derivatives", auto.metadata)
        with patch.object(_signed, "verify", side_effect=Unsupported("bad coupling")):
            ordinary = mosaic.calculate(a, self.net)
            self.assertNotIn("symmetry_method", ordinary.metadata)
            self.assertEqual(ordinary.metadata["cuda_route"], "split")
            self.assertNotIn("optimization_reason", ordinary.metadata)
            self.assertEqual(ordinary.metadata["engine"], "gpu-mace")
            check(ordinary, auto, mask=False, extended=True)
        planner = _build.Planner(self.net, "auto", None, None)
        c = mosaic.Crystal.from_ase(a)
        p = self.net._support(c)[0]
        info = {"admission_bytes": 1}
        self.assertIsNone(_signed.choose(self.net, c, p, 1, info))
        self.assertEqual(info, {"admission_bytes": 1})
        a.positions[1, 0] = np.nextafter(a.positions[1, 0], np.inf)
        c = mosaic.Crystal.from_ase(a)
        q = planner.prepare(self.net._support(c), crystal=c)
        # One changed x coordinate breaks every operation reversing x.
        # The independent y and z reflections still act exactly.
        self.assertIsInstance(q.density, _signed.Plan)
        g = q.density.layout.g
        self.assertEqual(g.order, 4)
        self.assertTrue(np.all(g.Q[:, 0, 0] == 1))
        with patch.object(_signed, "choose", return_value=None):
            reference = mosaic.calculate(a, self.net)
        check(reference, mosaic.calculate(a, self.net), mask=False, extended=True)
        self.assertEqual(q.details["engine"], "gpu-mace")

    def test_wrapped_perovskite_on_caller_stream(self):
        import torch
        from ase import Atoms

        import mosaic
        from mosaic._comparison import block_error, blocks
        from mosaic.gpu import _signed

        a = Atoms(
            "SrTiO3",
            scaled_positions=np.vstack([np.zeros(3), np.full(3, 0.5), 0.5 * (1 - np.eye(3))]),
            cell=3.90625 * np.eye(3),
            pbc=True,
        )
        with patch.object(_signed, "choose", return_value=None):
            full = mosaic.calculate(a, self.net)
        shifts = np.array([[0, 0, 0], [-1, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, 0]])
        a.positions += shifts @ a.cell.array + [1.0, -0.25, 0.125]
        stream = torch.cuda.Stream(device=self.net.device)
        stream.wait_stream(torch.cuda.current_stream(self.net.device))
        with torch.cuda.stream(stream):
            fc = mosaic.calculate(a, self.net)
        stream.synchronize()
        self.assertEqual(fc.metadata["symmetry_method"], "signed-joint-links")
        self.assertEqual(fc.metadata["signed_transform"], "cuda-gather")
        self.assertEqual(fc.metadata["engine"], "gpu-mace")
        original_basis = {
            (i, j, tuple(shifts[j] - shifts[i] + r)): b for i, j, r, b in fc.iter_blocks()
        }
        self.assertLess(block_error(blocks(full), original_basis), 1e-8)
        np.testing.assert_allclose(full.forces, fc.forces, atol=1e-8, rtol=0)
        with (
            patch.object(_signed.Plan, "average", side_effect=ArithmeticError("late lift")),
            self.assertRaisesRegex(ArithmeticError, "late lift"),
        ):
            mosaic.calculate(a, self.net)
