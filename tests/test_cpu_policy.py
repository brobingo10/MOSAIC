"""The CPU decisions are per build. Explicit requests keep their old semantics."""

import importlib.util
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np


def check_threads(test, table):
    import torch

    from mosaic.models import execution_report

    report = execution_report(table)
    test.assertEqual(report["cpu_threads"], torch.get_num_threads())
    test.assertGreaterEqual(report["native_threads"], 1)
    test.assertLessEqual(report["native_threads"], report["cpu_threads"])


def require_library():
    from mosaic._accelerate import cpu

    if cpu.library() is None:
        raise unittest.SkipTest("requires the optional CPU library")


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class OptionalLibrary(unittest.TestCase):
    def test_unavailable_or_incompatible(self):
        from mosaic._accelerate import cpu

        # Bypass the memoization without displacing an already loaded library.
        load = cpu.library.__wrapped__
        with patch.object(cpu.ctypes, "CDLL", side_effect=OSError("absent")):
            self.assertIsNone(load())
        for abi in (0, 1, 2):
            lib = Mock(spec=["mosaic_cpu_abi"])
            lib.mosaic_cpu_abi.return_value = abi
            with patch.object(cpu.ctypes, "CDLL", return_value=lib):
                self.assertIsNone(load())


@unittest.skipUnless(os.getenv("MOSAIC_TEST_MACE") == "1", "opt in to MACE-OMAT")
class MacePolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ase import Atoms

        import mosaic

        cls.model = mosaic.load_backend("mace", device="cpu")
        cls.diamond = Atoms(
            "Si2",
            positions=[[0.0, 0.0, 0.0], [1.359375] * 3],
            cell=(1 - np.eye(3)) * 2.71875,
            pbc=True,
        )

    @staticmethod
    def strip(n):
        from ase import Atoms

        x = np.arange(n)
        pos = np.array([2.06, 7.5, 8.5]) + np.random.default_rng(61528 + n).uniform(
            -1, 1, (n, 3)
        ) * [0.13, 0.055, 0.21]
        pos[:, 1] += 5.03 * x
        return Atoms(
            numbers=np.where(x % 3 == 1, 30, 29),
            positions=pos,
            cell=[4.12, 15 + 5.03 * (n - 1), 17.0],
            pbc=True,
        )

    def test_non_overlapping_automatic_programs(self):
        import torch

        import mosaic
        from mosaic._accelerate.mace_symmetry import REDUCE

        require_library()
        for n in (12, 84):
            info = mosaic.plan(self.strip(n), self.model)
            self.assertEqual(info["engine"], "omat")
            self.assertEqual(info["acceleration_status"], "selected")
            self.assertEqual(info["edge_derivatives"], "cpu")
            self.assertNotIn("symmetry_method", info)
            self.assertEqual(info["site_batch"], min(16, max(4, torch.get_num_threads())))
            self.assertEqual(info["site_layers"], [1, 2])
            self.assertEqual(info["site_variant"], "composed")
            self.assertTrue(info["reduced_polynomial"])
            self.assertNotIn("native_threads", info)
        info = mosaic.plan(self.diamond, self.model)
        self.assertEqual(info["symmetry_method"], REDUCE)
        self.assertNotIn("edge_derivatives", info)
        self.assertLess(info["orbit_edges"], 92)
        self.assertEqual(mosaic.plan(self.diamond.repeat((2, 1, 1)), self.model)["engine"], "cover")

    def test_expanded_diamond_splits_full_list(self):
        import mosaic

        # An exact group alone does not meet the measured density threshold.
        a = self.diamond.copy()
        a.set_cell((1 - np.eye(3)) * 4.5, scale_atoms=True)
        info = mosaic.plan(a, self.model)
        self.assertEqual(info["engine"], "omat")
        self.assertNotIn("symmetry_method", info)
        self.assertIn(info["edge_derivatives"], ("cpu", "torch"))

    def test_periodic_four_neighbour_network_splits_full_list(self):
        from ase import Atoms

        import mosaic

        # Close the strip along its length. All three receivers have four
        # neighbours, including two translated copies of the same atom.
        a = Atoms(
            "CuZnNi",
            positions=[[0.0, i * 5.03, 0.0] for i in range(3)],
            cell=[4.12, 3 * 5.03, 17.0],
            pbc=True,
        )
        support, _ = self.model._support(mosaic.Crystal.from_ase(a))
        self.assertEqual((support.degree, len(support.src)), (4, 12))
        info = mosaic.plan(a, self.model)
        self.assertEqual(info["engine"], "omat")
        self.assertEqual(info["acceleration_status"], "selected")
        self.assertNotIn("symmetry_method", info)
        self.assertIn(info["edge_derivatives"], ("cpu", "torch"))

    def test_split_and_first_layer_have_independent_preflight(self):
        import mosaic
        from mosaic._accelerate import Unsupported, mace_projection

        require_library()
        atoms = self.strip(12)
        for small in (2, 5):
            info = mosaic.plan(self.strip(small), self.model)
            self.assertEqual(info["edge_derivatives"], "cpu")
            self.assertNotIn("site_batch", info)
        with patch("mosaic._accelerate.mace_joint.Polynomial.supports", return_value=False):
            info = mosaic.plan(atoms, self.model)
            self.assertEqual(info["edge_derivatives"], "cpu")
            self.assertNotIn("reduced_polynomial", info)
            self.assertIn("site_batch", info)
        with patch.object(mace_projection, "compose", side_effect=Unsupported("path order")):
            info = mosaic.plan(atoms, self.model)
            self.assertEqual(info["edge_derivatives"], "cpu")
            self.assertNotIn("site_batch", info)
        atoms.numbers[2] = 28
        info = mosaic.plan(atoms, self.model)
        self.assertEqual(info["edge_derivatives"], "cpu")
        self.assertNotIn("site_batch", info)
        self.assertEqual(mosaic.plan(self.strip(85), self.model)["edge_derivatives"], "cpu")

    def test_grouped_link_limits_keep_the_first_projection(self):
        import mosaic
        from mosaic._accelerate import mace_edges

        require_library()
        atoms = self.strip(12)
        with patch("torch.get_num_threads", return_value=8):
            wide = mosaic.plan(atoms, self.model)
            with patch.object(mace_edges, "_EDGE_TILE", 7):
                tiled = mosaic.plan(atoms, self.model)
        self.assertEqual(wide["site_layers"], [1, 2])
        self.assertEqual(tiled["site_layers"], [1])
        self.assertEqual(tiled["site_batch"], 8)
        self.assertEqual(tiled["site_transport"], "incoming-links")
        self.assertLess(tiled["split_workspace_bytes"], wide["split_workspace_bytes"])

    def test_automatic_without_compiled_code(self):
        import mosaic
        from mosaic._accelerate import cpu

        atoms = self.strip(12)
        with patch.object(cpu, "library", return_value=None):
            info = mosaic.plan(atoms, self.model)
            self.assertEqual(info["edge_derivatives"], "torch")
            self.assertNotIn("reduced_polynomial", info)
            self.assertNotIn("site_batch", info)
            portable = mosaic.calculate(atoms, self.model)
            self.assertNotIn("native_threads", portable.metadata)
            disabled = mosaic.plan(self.diamond, self.model)
            self.assertEqual(disabled["engine"], "omat")
            self.assertNotIn("symmetry_method", disabled)
        backend = mosaic.load_backend("mace", engine="product", device="cpu")
        ordinary = mosaic.calculate(atoms, backend)
        np.testing.assert_array_equal(portable.R, ordinary.R)
        np.testing.assert_allclose(portable.B, ordinary.B, rtol=0, atol=1.0e-10)

    def test_recheck_geometry_threads_and_model(self):
        import mosaic

        require_library()
        a = self.diamond.copy()
        info = mosaic.plan(a, self.model)
        a.positions[1] += [0.013, -0.021, 0.007]
        changed = mosaic.plan(a, self.model)
        self.assertEqual(changed["engine"], "omat")
        # Inversion still exchanges the two sites of the same species.
        self.assertEqual(changed["group"], 2)
        self.assertEqual(changed["orbit_sites"], 1)
        self.assertEqual(changed["orbit_edges"], 46)
        self.assertEqual(changed["symmetry_method"], info["symmetry_method"])
        self.assertNotIn("edge_derivatives", changed)
        with patch("torch.get_num_threads", return_value=2):
            signed = mosaic.plan(self.diamond, self.model)
            self.assertEqual(signed["symmetry_method"], info["symmetry_method"])
            self.assertEqual(signed["cpu_threads"], 2)
            strip = mosaic.plan(self.strip(12), self.model)
            self.assertEqual(strip["edge_derivatives"], "cpu")
            self.assertEqual(strip["cpu_threads"], 2)
        with patch("torch.get_num_threads", return_value=8):
            self.assertEqual(mosaic.plan(self.strip(12), self.model)["site_batch"], 8)
        with self.model.model.readouts[0].register_forward_hook(lambda *args: None):
            self.assertNotIn("symmetry_method", mosaic.plan(self.diamond, self.model))
        self.assertEqual(
            info["symmetry_method"], mosaic.plan(self.diamond, self.model)["symmetry_method"]
        )

    def test_exact_subgroup_with_a_single_representable_step(self):
        from ase import Atoms

        import mosaic
        from mosaic._accelerate.mace_symmetry import REDUCE

        require_library()
        a = Atoms("CsCl", positions=[[0.0] * 3, [2.0625] * 3], cell=[4.125] * 3, pbc=True)
        self.assertEqual(mosaic.plan(a, self.model)["group"], 8)
        a.positions[1, 0] = np.nextafter(a.positions[1, 0], np.inf)
        table = mosaic.calculate(a, self.model)
        check_threads(self, table)
        self.assertEqual(table.metadata["symmetry_method"], REDUCE)
        self.assertEqual(table.metadata["group"], 4)
        self.assertEqual(table.metadata["orbit_edges"], 22)
        ordinary = mosaic.load_backend("mace", device="cpu", engine="product")
        reference = mosaic.calculate(a, ordinary)
        np.testing.assert_array_equal(table.R, reference.R)
        np.testing.assert_allclose(table.B, reference.B, rtol=0, atol=1e-10)
        for axis in (1, 2):
            for _ in range(axis + 1):
                a.positions[1, axis] = np.nextafter(a.positions[1, axis], np.inf)
        plan = mosaic.plan(a, self.model)
        self.assertEqual(plan["engine"], "omat")
        self.assertEqual(plan["acceleration_status"], "selected")
        self.assertEqual(plan["edge_derivatives"], "cpu")
        self.assertNotIn("symmetry_method", plan)

    def test_explicit_and_numerical_failures(self):
        import mosaic
        from mosaic._accelerate import cpu

        require_library()
        n = self.strip(12)
        manual = mosaic.load_backend("mace", engine="product", device="cpu")
        ordinary = mosaic.calculate(n, manual)
        self.assertEqual(ordinary.metadata["engine"], "omat")
        self.assertNotIn("edge_derivatives", ordinary.metadata)
        with patch("torch.set_num_threads", side_effect=AssertionError("modified thread budget")):
            auto = mosaic.calculate(n, self.model)
        check_threads(self, auto)
        self.assertEqual(auto.metadata["versions"], ordinary.metadata["versions"])
        np.testing.assert_array_equal(auto.R, ordinary.R)
        np.testing.assert_allclose(auto.B, ordinary.B, atol=1.0e-10, rtol=0)
        with (
            patch.object(cpu, "split", side_effect=ArithmeticError("split derivative")),
            self.assertRaisesRegex(ArithmeticError, "split derivative"),
        ):
            mosaic.calculate(n, self.model)
        with (
            patch.object(cpu, "links", side_effect=ArithmeticError("image link")),
            self.assertRaisesRegex(ArithmeticError, "image link"),
        ):
            mosaic.calculate(self.diamond, self.model)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_NEQUIP") == "1", "opt in to NequIP-S")
class NequipPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ase.build import bulk

        import mosaic

        cls.a = bulk("Si", "diamond", a=5.54, cubic=True)
        cls.a.positions += np.random.default_rng(404801).normal(0.0, 0.006, (8, 3))
        cls.model = mosaic.load_backend("nequip", device="cpu")

    def test_automatic_explicit_and_unavailable(self):
        import mosaic
        from mosaic._accelerate import cpu

        a = self.a
        for request in ("packed", "joint"):
            explicit = mosaic.load_backend("nequip", acceleration=request, device="cpu")
            plan = mosaic.plan(a, explicit)
            self.assertEqual(plan["engine"], request)
            self.assertNotIn("fused_scatter", plan)
        with patch.object(cpu, "library", lambda: None):
            self.assertEqual(mosaic.plan(a, self.model)["engine"], "joint")
        if cpu.library() is None:
            self.assertEqual(mosaic.plan(a, self.model)["engine"], "joint")
            return
        with patch("torch.get_num_threads", return_value=3):
            info = mosaic.plan(a, self.model)
        self.assertEqual(info["cpu_threads"], 3)
        self.assertTrue(info["fused_scatter"])
        self.assertEqual(info["engine"], "packed")
        with (
            patch.object(cpu, "scatter", side_effect=ArithmeticError("native scatter")),
            self.assertRaisesRegex(ArithmeticError, "native scatter"),
        ):
            mosaic.calculate(a, self.model)

    def test_ragged_wrapped_ordered_images(self):
        import mosaic

        require_library()
        a = self.a.copy()
        del a[4]
        reference = mosaic.calculate(
            a, mosaic.load_backend("nequip", acceleration="joint", device="cpu")
        )
        shifts = np.random.default_rng(737).integers(-1, 2, size=(7, 3))
        a.positions += shifts @ a.cell.array
        table = mosaic.calculate(a, self.model)
        check_threads(self, table)
        self.assertTrue(table.metadata["fused_scatter"])
        actual = {key[:3]: key[3] for key in table.iter_blocks()}
        for i, j, r, block in reference.iter_blocks():
            target = tuple(np.asarray(r) + shifts[i] - shifts[j])
            np.testing.assert_allclose(actual.pop((i, j, target)), block, rtol=0, atol=1.0e-10)
        self.assertFalse(actual)
