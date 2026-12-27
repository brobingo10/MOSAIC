"""Geometry, projection and API tests that require no trained model."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import BACKENDS, Crystal, IFCs, calculate, load_backend, plan
from mosaic._support import Support


class ImageLabels(unittest.TestCase):
    def test_paths_and_pair_addresses(self):
        # Two images of the same sender, self-images and paths returning to the origin.
        src = np.array([0, 0, 1, 1, 1, 1])
        dst = np.array([1, 1, 0, 0, 1, 1])
        s = np.array([[1, -2, 0], [0, 0, 0], [-1, 2, 0], [0, 0, 0], [0, 0, 1], [0, 0, -1]])
        p = Support(2, src, dst, s, depth=3)
        old = [{(i, 0, 0, 0)} for i in range(2)]
        for k in range(1, 4):
            new = [row.copy() for row in old]
            for j, i, shift in zip(src, dst, s, strict=True):
                new[i].update((a, *tuple(t - shift)) for a, *t in old[j])
            for i in range(2):
                a, t = p.decode(p.orders[k][i])
                labels = [(j, *r) for j, r in zip(a, t, strict=True)]
                self.assertEqual(labels[0], (i, 0, 0, 0))
                self.assertEqual(len(labels), len(new[i]))
                self.assertEqual(set(labels), new[i])
                left, right = p.pairs(k, i)
                for x, y in np.ndindex(len(a), len(a)):
                    idx = np.unravel_index(left[x] + right[y], (2, *p.out_dims, 2))
                    self.assertEqual(idx, (a[x], *(t[y] - t[x] + p.ranges), a[y]))
            old = new

    def test_single_layer_plan(self):
        p = Support(1, np.array([0]), np.array([0]), np.array([[1, 0, 0]]), depth=1)
        self.assertEqual(p.cost()["reached"], [1, 2])
        self.assertEqual(p.cost(4)["fp64_hidden_peak"], 0)

    def test_empty_receiver_is_still_a_sender(self):
        edges = np.array([0, 0]), np.array([1, 1]), np.array([[0, 0, 0], [-1, 0, 0]])
        with self.assertRaisesRegex(ValueError, "isolated site"):
            Support(2, *edges, depth=3)
        p = Support(2, *edges, depth=3, allow_empty_receivers=True)
        self.assertEqual(p.cost()["reached"], [2, 4, 4, 4])
        self.assertEqual(p.counts[-1], [1, 3])
        np.testing.assert_array_equal(p.gather(3, 0)[0], [])
        np.testing.assert_array_equal(p.gather(3, 1)[0], [1, 2])

    def test_named_api_errors(self):
        c = Crystal(np.eye(3), [[0, 0, 0]], [6], [12])
        with patch.dict(os.environ, {}, clear=True):
            for name in BACKENDS:
                with self.assertRaisesRegex(ValueError, name.upper() + "_CHECKPOINT"):
                    calculate(c, name)
        with self.assertRaisesRegex(ValueError, "unknown backend"):
            load_backend("unknown")
        for func in (calculate, plan):
            with self.assertRaisesRegex(ValueError, "options"):
                func(c, object(), device="cpu")

    def test_ordered_reference_rows(self):
        from mosaic._comparison import compare

        # Two atoms coupled across the cell boundary. Independent central
        # rows distinguish +1 from -1 even though Gamma cannot.
        c = Crystal(np.eye(3), [[0, 0, 0], [0.5, 0, 0]], [6, 14], [12, 28])
        k = np.diag([1.0, 2.0, 3.0])
        zero, right, left = (0, 0, 0), (1, 0, 0), (-1, 0, 0)
        data = [(0, 0, zero, k), (1, 1, zero, k), (0, 1, right, -k), (1, 0, left, -k)]
        forces = np.zeros((2, 3))
        fc = IFCs.from_blocks(c, data, forces=forces, metadata={"energy_eV": 0.0})
        rows = np.zeros((2, 3, 3, 2, 3))
        rows[0, :, 0, 0] = rows[1, :, 0, 1] = k
        rows[0, :, 1, 1] = rows[1, :, 2, 0] = -k
        mapping = {(0, 0, 0): zero, (1, 1, 0): zero, (0, 1, 1): right, (1, 0, 2): left}
        ref = (0.0, forces, rows)
        result = compare(fc, (3, 1, 1), ref, mapping)
        self.assertEqual(result["candidates"], result["blocks"])
        self.assertLess(max(result["max_abs"].values()), 1e-10)
        self.assertGreater(result["reversed_phase_error_eV_A2"], 1)
        del mapping[1, 0, 2]
        with self.assertRaisesRegex(ValueError, "spurious"):
            compare(fc, (3, 1, 1), ref, mapping)

    def test_skew_cell_reconstruction(self):
        from mosaic._comparison import normals, reconstruct

        # Independent integer plane sums for nonsymmetric, nonzero-mean data.
        p = 5
        rows = np.random.default_rng(541).normal(size=(2, 3, p**3, 2, 3))
        measurements = np.zeros((len(normals(p)), 2, 3, p, 2, 3))
        for d, (a, b, c) in enumerate(normals(p)):
            for k, (x, y, z) in enumerate(np.ndindex(p, p, p)):
                residue = (a * x + b * y + c * z) % p
                measurements[d, :, :, residue] += rows[:, :, k]
        np.testing.assert_allclose(reconstruct(measurements), rows, rtol=0, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "prime"):
            normals(4)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            reconstruct(measurements[:-1])

    def test_saved_models_use_same_solver(self):
        root = Path(__file__).resolve().parents[1]
        for source in ("tests/la.legacy.npz", "mosaic/data/la.mace.ifc.npz"):
            fc = IFCs.load(root / source)
            self.assertLess(fc.asr, 1e-10)
            self.assertLess(fc.reciprocity, 1e-10)
            q = np.indices((3, 2, 4)).reshape(3, -1).T / [3, 2, 4]
            a = fc.mesh_frequencies((3, 2, 4))
            b = fc.frequencies(q)
            np.testing.assert_allclose(a * abs(a), b * abs(b), rtol=0, atol=1e-10)
            self.assertGreater(abs(fc.hessian(q[1]).imag).max(), 0.1)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("ase"), "requires local extra"
)
class Projection(unittest.TestCase):
    def test_linear_layers_can_give_long_range_curvature(self):
        """Periodic gradients vanish. The independent images form a fourth difference."""
        import torch

        from mosaic.local import LocalModel

        def first(center, neighbors, r):
            return r[:, 0].sum()

        def second(center, neighbors, r):
            return neighbors.sum() - 2 * center

        def energy(center, neighbors, r):
            return 0.5 * center.square()

        c = Crystal(np.diag([1.0, 7.0, 8.0]), [[0.0, 0.0, 0.0]], [6], [12])
        model = LocalModel(
            "finite-range polynomial", 1.5, lambda z: z[:, None], (first, second, energy)
        )
        with torch.no_grad():
            fc = calculate(c, model)
        np.testing.assert_array_equal(fc.R[:, 0], np.arange(-4, 5))
        expected = np.zeros_like(fc.B)
        expected[:, 0, 0] = [1, -8, 28, -56, 70, -56, 28, -8, 1]
        np.testing.assert_array_equal(expected, fc.B)
        np.testing.assert_array_equal(fc.forces, 0)

    def test_wrong_digest_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "unknown.model"
            file.write_bytes(b"not a checkpoint")
            for name in ("mace", "nequip", "sevennet"):
                for options in (
                    {},
                    {"sha256": "X" * 64},
                    {"sha256": "0" * 64, "trust_checkpoint": True},
                ):
                    with (
                        self.subTest(name=name, options=options),
                        patch("torch.load", side_effect=AssertionError("unexpected load")),
                        patch(
                            "torch.package.PackageImporter",
                            side_effect=AssertionError("unexpected load"),
                        ),
                        self.assertRaisesRegex(ValueError, "SHA-256"),
                    ):
                        load_backend(name, file, **options)
