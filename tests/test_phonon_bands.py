"""Check the original IFC basis, path topology and signed frequencies."""

import csv
import io
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import Crystal, IFCs
from mosaic.bands import Segment, SymmetryError, band_path, band_structure

EXAMPLE = Path(__file__).resolve().parents[1] / "mosaic/data/la.mace.ifc.npz"


def table(c):
    # Deliberately anisotropic and not projected at Gamma. Frequencies distinguish
    # directions even when the geometry alone would allow a symmetry reduction.
    d = 3 * len(c)
    k = np.diag(np.linspace(-1, 3, d))
    return IFCs(c, [[0, 0, 0], [1, 0, 0], [-1, 0, 0]], [3 * k, -k, -k])


def silicon(conventional=False):
    a = 5.43
    lattice = (np.ones((3, 3)) - np.eye(3)) * a / 2
    sites = np.zeros((1, 3))
    if conventional:
        sites = np.vstack((sites, lattice))
        lattice = np.eye(3) * a
    xyz = np.vstack((sites, sites + a / 4))
    return Crystal(lattice, xyz, [14] * len(xyz), [28.085] * len(xyz))


class ExplicitBands(unittest.TestCase):
    def setUp(self):
        self.fc = table(Crystal([[2, 0, 0], [1, 3, 0], [0, 0, 4]], [[0, 0, 0]], [6], [12]))
        self.vertices = [
            ("Γ", [0, 0, 0]),
            ("X", [0.5, 0, 0]),
            None,
            ("L", [0, 0, 0.5]),
            ("Γ", [0, 0, 0]),
            ("Y", [0, 0.5, 0]),
        ]

    def test_metric_slices_and_signed_modes(self):
        with patch.object(
            IFCs, "dynamical_matrix", autospec=True, side_effect=IFCs.dynamical_matrix
        ) as dm:
            b = band_structure(self.fc, self.vertices, intervals=2, batch=4)
        self.assertEqual([len(call.args[1]) for call in dm.call_args_list], [4, 4, 1])
        self.assertEqual(b.units["frequency"], "THz")
        self.assertEqual(b.units["distance"], "Å⁻¹")
        self.assertEqual(
            b.segments,
            (
                Segment(0, 3, "Γ", "X", False),
                Segment(3, 6, "L", "Γ", True),
                Segment(6, 9, "Γ", "Y", False),
            ),
        )
        self.assertEqual([label for _, label in b.ticks], ["Γ", "X|L", "Γ", "Y"])
        # Dual to the skew direct rows: b1/(2π) = (1/2, -1/6, 0).
        lengths = np.pi * np.array([np.hypot(1 / 2, 1 / 6), 1 / 4, 1 / 3])
        np.testing.assert_allclose(np.diff([x for x, _ in b.ticks]), lengths, atol=1e-14)
        np.testing.assert_allclose(
            np.diff(b.distances),
            [
                lengths[0] / 2,
                lengths[0] / 2,
                0,
                lengths[1] / 2,
                lengths[1] / 2,
                0,
                lengths[2] / 2,
                lengths[2] / 2,
            ],
        )
        expected = np.array(
            [
                [0, 0, 0],
                [0.25, 0, 0],
                [0.5, 0, 0],
                [0, 0, 0.5],
                [0, 0, 0.25],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0.25, 0],
                [0, 0.5, 0],
            ]
        )
        np.testing.assert_array_equal(b.qpoints, expected)
        np.testing.assert_allclose(b.frequencies, self.fc.frequencies(expected))
        self.assertTrue((b.frequencies[:, 0] < 0).all())
        self.assertTrue((np.diff(b.frequencies, axis=1) >= 0).all())
        self.assertNotEqual(b.frequencies[2, 0], b.frequencies[3, 0])

    def test_csv_round_trip(self):
        b = band_structure(self.fc, self.vertices, intervals=2)
        stream = io.StringIO()
        b.write_csv(stream)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([row["label"] for row in rows], ["Γ", "", "X", "L", "", "Γ", "Γ", "", "Y"])
        self.assertEqual([int(row["segment"]) for row in rows], [0] * 3 + [1] * 3 + [2] * 3)
        self.assertEqual([i for i, r in enumerate(rows) if int(r["break_before"])], [3])
        for j, row in enumerate(rows):
            self.assertEqual(float(row["distance_A^-1"]), b.distances[j])
            np.testing.assert_array_equal(
                [float(row[key]) for key in ("qx", "qy", "qz")], b.qpoints[j]
            )
            values = [float(row[f"nu_{i}_THz"]) for i in range(1, 4)]
            np.testing.assert_array_equal(values, b.frequencies[j])

    def test_reject_bad_sampling_and_vertices(self):
        for options in (
            {"intervals": 0},
            {"intervals": True},
            {"batch": -2},
            {"symprec": 0},
            {"symprec": np.inf},
            {"symprec": [1]},
        ):
            with self.subTest(options), self.assertRaises(ValueError):
                band_structure(self.fc, self.vertices, **options)
        for route in (
            [],
            [None],
            self.vertices[:1],
            self.vertices[:3],
            self.vertices + [None],
            "G:0,0,0 X:0,0,0",
            "G:0,0,0 :1,2,3",
            "G:0,0,0 X:nan,0,0",
            "G:0,0,0 X:0,1",
            "X:0,0,0 | Y:1,1,1",
            "G:0,0,0 X:.5,0,0 |",
        ):
            with self.subTest(route), self.assertRaises(ValueError):
                band_path(self.fc.crystal, route)


@unittest.skipUnless(find_spec("seekpath"), "requires the bands extra")
class AutomaticBands(unittest.TestCase):
    def test_primitive_silicon_hpkot(self):
        fc = table(silicon())
        b = band_structure(fc, intervals=4, symprec=2e-5)
        self.assertEqual(b.metadata["convention"], "HPKOT")
        self.assertEqual(b.metadata["spacegroup_number"], 227)
        self.assertFalse(b.metadata["is_supercell"])
        self.assertEqual(b.metadata["symprec_angstrom"], 2e-5)
        self.assertEqual(
            [name for _, name in b.ticks], ["GAMMA", "X", "U|K", "GAMMA", "L", "W", "X"]
        )
        self.assertEqual([i for i, s in enumerate(b.segments) if s.break_before], [2])
        g, x, u, k, l, w = np.array(
            [
                [0, 0, 0],
                [0.5, 0, 0.5],
                [0.625, 0.25, 0.625],
                [0.375, 0.375, 0.75],
                [0.5, 0.5, 0.5],
                [0.5, 0.25, 0.75],
            ]
        )
        ends = [(g, x), (x, u), (k, g), (g, l), (l, w), (w, x)]
        q = np.vstack([np.linspace(a, z, 5) for a, z in ends])
        np.testing.assert_allclose(b.qpoints, q, atol=1e-14)
        np.testing.assert_allclose(b.frequencies, fc.frequencies(q), atol=1e-13)
        self.assertEqual(b.frequencies.shape, (30, 6))
        self.assertAlmostEqual(b.ticks[1][0], 2 * np.pi / 5.43)

    def test_rotated_sheared_primitive(self):
        # A = M diag(a,b,c) O. Fractional reciprocal columns transform by M.
        # Undo the rotation independently by constructing the Cartesian X and S.
        m = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]])
        rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
        cell = m @ np.diag([2.1, 3.2, 4.5]) @ rotation
        fc = table(Crystal(cell, [[0, 0, 0]], [6], [12]))
        b = band_structure(fc, intervals=2)
        self.assertFalse(b.metadata["is_supercell"])
        self.assertEqual([s.end_label for s in b.segments[:2]], ["X", "S"])
        x = np.pi * rotation[0] / 2.1
        s = x + np.pi * rotation[1] / 3.2
        ref = np.array([0 * x, x / 2, x, x, (x + s) / 2, s]) @ cell.T / (2 * np.pi)
        np.testing.assert_allclose(b.qpoints[:6], ref, atol=1e-14)
        np.testing.assert_allclose(b.frequencies[:6], fc.frequencies(ref), atol=1e-13)
        self.assertAlmostEqual(b.distances[5], np.pi * (1 / 2.1 + 1 / 3.2))

    def test_conventional_silicon_keeps_all_branches(self):
        fc = table(silicon(conventional=True))
        with self.assertWarnsRegex(UserWarning, "primitive.*folded"):
            b = band_structure(fc, intervals=2)
        self.assertTrue(b.metadata["is_supercell"])
        self.assertEqual(b.frequencies.shape, (18, 24))
        # X is a reciprocal lattice vector of this input. Do not wrap it to Γ.
        q = [[0, 0, 0], [0, 0.5, 0], [0, 1, 0]]
        np.testing.assert_allclose(b.qpoints[:3], q, atol=1e-14)
        np.testing.assert_allclose(b.frequencies[:3], fc.frequencies(q))
        self.assertAlmostEqual(b.distances[2], 2 * np.pi / 5.43)

    def test_isotope_order_and_original_table(self):
        c = Crystal(np.diag([4, 3, 3]), [[0, 0, 0], [2, 0, 0]], [14, 14], [29, 28])
        fc = table(c)
        arrays = [c.cell, c.positions, c.numbers, c.masses, fc.R, fc.B]
        before = [a.copy() for a in arrays]
        b = band_structure(fc, intervals=2)
        self.assertFalse(b.metadata["is_supercell"])
        for original, saved in zip(arrays, before, strict=True):
            np.testing.assert_array_equal(original, saved)
        np.testing.assert_allclose(b.frequencies, fc.frequencies(b.qpoints))

    def test_left_handed_triclinic_primitive(self):
        # Reversing one direct row changes the corresponding q coordinate.
        cell = np.array([[4, 0.4, 0.3], [0.7, 5, 0.1], [0.3, 0.6, 5.9]])
        xyz = [[0, 0, 0], [1.35, 1.21, 2.5]]
        flip = np.diag([1, -1, 1])
        right = band_path(Crystal(cell, xyz, [14, 8], [28, 16]))
        left = band_path(Crystal(flip @ cell, xyz, [14, 8], [28, 16]))
        self.assertEqual(left.metadata["spacegroup_number"], 1)
        self.assertFalse(left.metadata["is_supercell"])
        np.testing.assert_allclose(left.qpoints, right.qpoints @ flip, atol=1e-14)
        np.testing.assert_allclose(left.distances, right.distances, atol=1e-14)

    def test_bundled_triclinic(self):
        fc = IFCs.load(EXAMPLE)
        b = band_structure(fc)
        self.assertEqual(b.metadata["spacegroup_number"], 1)
        self.assertEqual(b.frequencies.shape, (287, 12))
        self.assertEqual(
            [s.break_before for s in b.segments], [False, True, False, True, False, True, False]
        )
        self.assertEqual(
            [label for _, label in b.ticks],
            ["GAMMA", "X|Y", "GAMMA", "Z|R", "GAMMA", "T|U", "GAMMA", "V"],
        )
        q = [
            [0, 0, 0],
            [0.5, 0, 0],
            [0, 0.5, -0.5],
            [-0.5, 0, 0.5],
            [0, 0.5, 0],
            [-0.5, 0.5, 0],
            [0, 0, 0.5],
            [0.5, 0.5, -0.5],
        ]
        indices = [0, 40, 41, 122, 123, 204, 205, 286]
        np.testing.assert_allclose(b.qpoints[indices], q, atol=1e-14)
        # Compare signed squared frequencies to avoid ill-conditioning at zero.
        nu = fc.frequencies(q)
        got = b.frequencies[indices]
        np.testing.assert_allclose(got * abs(got), nu * abs(nu), atol=1e-12)
        self.assertAlmostEqual(b.distances[-1], 2.818427769869233)
        self.assertAlmostEqual(b.frequencies.min(), -0.6125968489295666)

    def test_failed_symmetry_can_use_explicit_path(self):
        c = Crystal(np.eye(3), np.zeros((2, 3)), [6, 6], [12, 12])
        with self.assertRaisesRegex(SymmetryError, r"--symprec.*--path"):
            band_path(c)
        self.assertEqual(band_path(c, "A:0,0,0 B:.5,0,0").qpoints.shape, (41, 3))
