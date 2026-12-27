"""Ordered two-leg products, independent Cartesian reference and destructive controls."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ["torch", "ase", "e3nn"]):
    raise unittest.SkipTest("requires torch, ase, e3nn")
from dataclasses import replace

import numpy as np
import torch

from mosaic._accelerate.frames import SlotFrame
from mosaic._accelerate.lattice import Unsupported
from mosaic._accelerate.representations import Band, contiguous, matrix, restricted
from mosaic._accelerate.symmetry import Group
from mosaic._accelerate.twosided import Products, forecast, slabs
from mosaic._images import ImageAccumulator
from mosaic._support import Support, periodic_graph
from tests.geometry_cases import structure


def geometry(case="cube", law="metric"):
    c = structure(case)
    a, b, s, _ = periodic_graph(c.to_ase(), 4.5)
    p = Support(len(c), a, b, s, 2)
    g = Group(c, law)
    g.edge_permutations(p)
    return SlotFrame(g, p, 2, g.rep[0])


def reference(f, layout):
    """Project arbitrary right packets on all physical slots. No copy grouping."""
    H = f.g.stabilizer[f.i]
    width = sum(b.copies * (2 * b.degree + 1) for b in layout)
    rng = np.random.default_rng(771903)
    x = torch.from_numpy(rng.normal(size=(f.width, width)))
    data = rng.normal(size=(f.size, 3, width))
    out = np.zeros_like(data)
    for op, order in zip(H, f.g.mapping(f.p, f.k, f.i, H), strict=True):
        q = f.g.Q[op]
        temp = q @ data
        value = np.zeros_like(temp)
        for band in layout:
            det = np.rint(np.linalg.det(q))
            if band.degree == 0:
                act = np.array([[1 if det > 0 else band.parity]])
            elif band.degree == 1:
                act = q if band.parity < 0 else det * q
            else:
                act = matrix(q, f.g.kind, band.degree, band.parity)
            ids = band.columns()
            value[..., ids] = temp[..., ids] @ act.T
        out[order] += value / len(H)
    right = torch.from_numpy(out)
    y = f.sample(right[f.rep])
    return x, y, right


def compute(f, layout, x, y, tile=3):
    bands = restricted(f, layout, x.shape[1])
    items = list(slabs(f, x, y, bands, tile))
    return [torch.cat([v[i] for v in items]) for i in [2, 3]]


ALPHA = contiguous([(5, (0, 1)), (8, (1, -1)), (3, (0, -1)), (4, (1, 1))])


class TwoLeg(unittest.TestCase):
    def test_polar_and_axial(self):
        for case in ["diamond", "wrapped", "shear", "turn", "broken", "cube"]:
            with self.subTest(case=case):
                f = geometry(case)
                x, y, right = reference(f, ALPHA)
                for tile in [1, 3, 100]:
                    raw, cart = compute(f, ALPHA, x, y, tile)
                    torch.testing.assert_close(raw, x @ right.flatten(0, 1).T, rtol=0, atol=2e-12)
                    torch.testing.assert_close(
                        cart,
                        f.dual_rows(x).flatten(0, 1) @ right.flatten(0, 1).T,
                        rtol=0,
                        atol=8e-11,
                    )

    def test_strided(self):
        layout = tuple(Band(l * l, 7, l, (-1) ** l, 16) for l in range(4))
        for law in ["proper_signs", "proper_axes", "signs"]:
            f = geometry(law=law)
            x, y, right = reference(f, layout)
            raw, _ = compute(f, layout, x, y)
            bands = restricted(f, layout, x.shape[1])
            self.assertEqual(sum(b.columns.numel() for b in bands), 7 * 16)
            self.assertEqual(sum(b.dim**2 for b in bands), 4 if law == "proper_signs" else 8)
            torch.testing.assert_close(raw, x @ right.flatten(0, 1).T, rtol=0, atol=2e-12)

    def test_sensitivity(self):
        f = geometry()
        x, y, right = reference(f, ALPHA)
        want = f.dual_rows(x).flatten(0, 1) @ right.flatten(0, 1).T
        layout = list(ALPHA)
        layout[1] = replace(layout[1], parity=1)
        _raw, got = compute(f, layout, x, y)
        self.assertGreater(float((got - want).abs().max()), 1e-3)

    def test_guards(self):
        f = geometry()
        x, y, right = reference(f, ALPHA)
        bad = list(ALPHA)
        bad[0] = replace(bad[0], start=1)
        with self.assertRaises(Unsupported):
            restricted(f, bad, x.shape[1])
        with self.assertRaises(Unsupported):
            matrix(np.eye(3), "metric", 2, 1)
        with self.assertRaises(Unsupported):
            matrix(np.eye(3), "metric", 0, 0)
        with self.assertRaises(ValueError):
            compute(f, ALPHA, x.float(), y.float())
        with self.assertRaises(ValueError):
            compute(f, ALPHA, x, y[:, :-1])
        with self.assertRaises(ValueError):
            compute(f, ALPHA, x, y, 0)
        bands = restricted(f, ALPHA, x.shape[1])
        self.assertEqual(forecast(f, bands, 4, 2)["choice"], "payload budget")
        ref = ImageAccumulator(f.p, "cpu")
        f.deposit(ref, x, right, 6)
        for policy, capacity, expected in [
            ("pair_audit", 4, False),
            ("pair_audit", 2**23, True),
            ("pair", 2**23, False),
        ]:
            acc = ImageAccumulator(f.p, "cpu")
            path = Products(policy, capacity)
            path.deposit(f, acc, x, y, ALPHA, lambda: right, 6)
            self.assertEqual(path.log[0]["paired"], expected)
            torch.testing.assert_close(acc.grid, ref.grid, rtol=0, atol=2e-10)

    def test_unknown_layout_falls_back(self):
        f = geometry()
        x, y, right = reference(f, ALPHA)
        expected = ImageAccumulator(f.p, "cpu")
        f.deposit(expected, x, right, 32)
        for layout in (
            (),
            (Band(0, 1, 50000, 1, 100001),),
            tuple(replace(b, parity=0) for b in ALPHA),
        ):
            acc = ImageAccumulator(f.p, "cpu")
            path = Products("pair", 2**26)
            path.deposit(f, acc, x, y, layout, lambda: right, 32)
            self.assertFalse(path.log[0]["paired"])
            torch.testing.assert_close(acc.grid, expected.grid, rtol=0.0, atol=0.0)

    def test_weak_and_trivial(self):
        for kind in ("proper_signs", "proper_axes"):
            self.assertEqual(Group(structure("weak"), kind).order, 2)
            self.assertEqual(Group(structure("broken"), kind).order, 1)
            f = geometry("broken", kind)
            bands = restricted(f, ALPHA, sum((2 * b.degree + 1) * b.copies for b in ALPHA))
            self.assertEqual(forecast(f, bands, 2**21, 64)["choice"], "no general frame saving")

    def test_unforced_choice(self):
        f = geometry(law="proper_axes")
        f = SlotFrame(f.g, f.p, f.k, f.i, invariant=True)
        bands = restricted(f, contiguous([(30, (0, 1))]), 30)
        self.assertEqual(forecast(f, bands, 2**27, 64)["choice"], "no general frame saving")
