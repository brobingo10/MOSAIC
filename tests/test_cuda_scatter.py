"""CUDA scalar scatter, ordered receiver incidences and explicit fallbacks."""

import os
import unittest
from unittest.mock import patch

import numpy as np


def periodic(vacancy):
    from ase.build import bulk

    a = bulk("Si", "diamond", a=5.54, cubic=True)
    a.positions += np.random.default_rng(404801).normal(0.0, 0.006, a.positions.shape)
    if vacancy:
        del a[4]
        a.positions[::2] += a.cell[0]
        a.positions[1] -= a.cell[2]
    return a


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_CUDA") == os.getenv("MOSAIC_TEST_NEQUIP") == "1",
    "opt in to NequIP on CUDA",
)
class ScatterCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mosaic

        cls.net = mosaic.load_backend("nequip", device="cuda:0")

    def test_all_addresses_and_unequal_counts(self):
        import torch

        import mosaic
        from mosaic.gpu import _images, _scatter

        for vacancy in (False, True):
            atoms = periodic(vacancy)
            p, _ = self.net._support(mosaic.Crystal.from_ase(atoms))
            ref = _images.Images(p, 2, self.net.device, padded=True)
            if vacancy:
                self.assertNotEqual(min(p.counts[2]), max(p.counts[2]))
            packed = _scatter.Receivers(p, self.net.device)
            first = _images.Images(p, 1, self.net.device, padded=True)
            for key in ("direct", "center", "pairs"):
                self.assertTrue(torch.equal(getattr(first, key), getattr(packed.first, key)))
            for key in ("direct", "center", "pairs", "ends"):
                self.assertTrue(torch.equal(getattr(ref, key), getattr(packed, key)))
            self.assertTrue(torch.equal(ref.links.ids, packed.links.ids))
            self.assertTrue(torch.equal(ref.links.ptr, packed.links.ptr))

    def test_direct_native_energy(self):
        from ase import Atoms

        import mosaic
        from mosaic.gpu import _scatter

        # Surround a compact, nonsymmetric fragment by more than two cutoffs.
        atoms = Atoms(
            "Si5",
            positions=[
                [0.0, 0.0, 0.0],
                [2.23, 0.1, 0.05],
                [0.0, 2.32, 0.08],
                [0.3, 0.4, 2.36],
                [2.2, 2.4, 1.8],
            ],
            cell=[30] * 3,
            pbc=True,
        )
        with patch.object(_scatter, "choose", _scatter.prepare):
            fc = mosaic.calculate(atoms, self.net)
            self.assertEqual(fc.metadata["device"], "cuda:0")
            self.assertEqual(fc.metadata["engine"], "gpu-nequip")
            self.assertEqual(fc.metadata["fused_scatter"], "cuda-receiver-lists")
            native = mosaic.validate(fc, self.net, method="direct")
            self.assertLess(native["max_abs"]["image_blocks_eV_A2"], 1e-8)

    def test_periodic(self):
        import mosaic
        from mosaic.gpu import _scatter
        from tests._compare import check

        a = periodic(True)
        with patch.object(_scatter, "choose", return_value=None):
            release = mosaic.calculate(a, self.net)
        fc = mosaic.calculate(a, self.net)
        self.assertEqual(fc.metadata["fused_scatter"], "cuda-receiver-lists")
        check(release, fc, mask=False, extended=True)
        with (
            patch.object(_scatter, "tables", side_effect=ArithmeticError("late scatter failure")),
            self.assertRaisesRegex(ArithmeticError, "late scatter failure"),
        ):
            mosaic.calculate(a, self.net)

    def test_layout_and_workspace(self):
        from dataclasses import replace

        import mosaic
        from mosaic.gpu import _build, _scatter

        b = self.net
        c = mosaic.Crystal.from_ase(periodic(False))
        p = b._support(c)
        plan = _build.Planner(b, "cuda", None, None).prepare(p, crystal=c)
        self.assertIsNone(plan.receiver)
        ops, s = plan.operations, plan.schedule
        info = {"admission_bytes": 1}
        self.assertIsNone(_scatter.choose(b, p[0], ops, s, 1, info))
        self.assertIsNone(_scatter.choose(b, p[0], ops, replace(s, angular_rows=0), 2**30, info))
        # Both address builders can drive one physical message row at a time.
        self.assertIs(
            _scatter.choose(b, p[0], ops, replace(s, angular_rows=1), 2**30, dict(info)),
            _scatter.tables,
        )
        with patch.object(ops[1].angular, "scalar", False):
            self.assertIsNone(_scatter.choose(b, p[0], ops, s, 2**30, info))
        self.assertEqual(info, {"admission_bytes": 1})
        auto = _build.Planner(b, "auto", None, None)
        self.assertIs(auto.prepare(p, crystal=c).receiver, _scatter.tables)
        limited = _build.Planner(b, "auto", plan.details["admission_bytes"], None)
        self.assertIsNone(limited.prepare(p, crystal=c).receiver)
