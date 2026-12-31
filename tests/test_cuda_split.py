"""CUDA density derivatives, site batching, admission and fallback tests."""

import os
import unittest
from unittest.mock import patch

import numpy as np


def strip(n):
    from ase import Atoms

    xyz = np.tile([2.06, 7.5, 8.5], (n, 1))
    xyz[:, 1] += np.arange(n) * 5.03
    xyz += np.random.default_rng(61528 + n).uniform(-1, 1, xyz.shape) * [0.13, 0.055, 0.21]
    xyz[::3, 0] += 4.12
    return Atoms(
        [29, 30, 28] * (n // 3) + [29, 30, 28][: n % 3],
        positions=xyz,
        cell=[4.12, 15 + 5.03 * (n - 1), 17],
        pbc=True,
    )


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_CUDA") == os.getenv("MOSAIC_TEST_MACE") == "1",
    "opt in to MACE-OMAT on CUDA",
)
class SplitCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mosaic

        cls.net = mosaic.load_backend("mace", device="cuda:0", tile=17)

    def test_direct_native_contact(self):
        """Short contact exercises density, ZBL, the skip and both mixed orders."""
        from ase import Atoms

        import mosaic
        from mosaic.gpu import _split

        atoms = Atoms(
            "CuZn", positions=[[0.0, 0.0, 0.0], [1.65, 0.23, 0.15]], cell=[27] * 3, pbc=True
        )
        for group in (False, True):
            with (
                self.subTest(group=group),
                patch.object(
                    _split, "choose", lambda *args, group=group: _split.prepare(*args, group=group)
                ),
            ):
                fc = mosaic.calculate(atoms, self.net)
                self.assertEqual(fc.metadata["edge_derivatives"], "torch-cuda")
                self.assertEqual("site_batch" in fc.metadata, group)
                self.assertEqual(fc.metadata["device"], "cuda:0")
                ref = mosaic.validate(fc, self.net, method="direct")
                self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1e-8)

    def test_grouped_with_species_and_unequal_widths(self):
        import mosaic
        from mosaic.gpu import _split
        from tests._compare import check

        for n in (5, 43):
            a = strip(n)
            with self.subTest(n=n):
                with patch.object(_split, "choose", return_value=None):
                    stock = mosaic.calculate(a, self.net)
                with patch.object(
                    _split, "choose", lambda *args: _split.prepare(*args, group=False)
                ):
                    sequential = mosaic.calculate(a, self.net)
                fc = mosaic.calculate(a, self.net)
                self.assertNotIn("site_batch", sequential.metadata)
                self.assertEqual(fc.metadata["site_batch"], min(n, 42))
                self.assertEqual(fc.metadata["site_layers"], [1, 2])
                self.assertEqual(fc.metadata["engine"], "gpu-mace")
                self.assertNotIn("symmetry_method", fc.metadata)
                check(stock, sequential, mask=False, extended=True)
                check(stock, fc, mask=False, extended=True)

    def test_dense_keeps_serial_sites(self):
        from ase import Atoms

        import mosaic
        from mosaic.gpu import _split
        from tests._compare import check

        a = Atoms(
            "Si2",
            positions=[[0.0, 0.0, 0.0], [1.39, 1.34, 1.37]],
            cell=2.715 * (1 - np.eye(3)),
            pbc=True,
        )
        with patch.object(_split, "choose", return_value=None):
            stock = mosaic.calculate(a, self.net)
        fc = mosaic.calculate(a, self.net)
        self.assertEqual(fc.metadata["edge_derivatives"], "torch-cuda")
        self.assertNotIn("site_batch", fc.metadata)
        check(stock, fc, mask=False, extended=True)

    def test_workspace_and_requested_backend(self):
        import mosaic
        from mosaic._accelerate import Unsupported, mace_edges
        from mosaic.gpu import _build, _split

        c = mosaic.Crystal.from_ase(strip(5))
        support = self.net._support(c)
        normal = _build.Planner(self.net, "auto", None, None)
        q = normal.prepare(support, crystal=c)
        self.assertIsNotNone(q.density)
        old = q.details["admission_bytes"] - q.details["split_workspace_bytes"]
        limited = _build.Planner(self.net, "auto", old, None)
        self.assertIsNone(limited.prepare(support, crystal=c).density)
        forced = _build.Planner(self.net, "cuda", None, None)
        self.assertIsNone(forced.prepare(support, crystal=c).density)
        info = {"admission_bytes": old, "schedule": q.details["schedule"]}
        self.assertIsNone(_split.choose(self.net, support[0], old, info))
        self.assertNotIn("edge_derivatives", info)
        with patch.object(mace_edges, "layout", side_effect=Unsupported("unqualified")):
            q = normal.prepare(support, crystal=c)
            self.assertIsNone(q.density)
            self.assertEqual(q.details["engine"], "gpu-mace")
        with (
            patch.object(_split.Plan, "build", side_effect=ArithmeticError("late failure")),
            self.assertRaisesRegex(ArithmeticError, "late failure"),
        ):
            mosaic.calculate(strip(5), self.net)
