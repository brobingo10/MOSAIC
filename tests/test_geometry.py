"""Independent small group and ordered image algebra, no trained weights."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ["torch", "ase"]):
    raise unittest.SkipTest("requires torch, ase")

import numpy as np
import torch

from mosaic import IFCs
from mosaic._accelerate.cover import check_cover, lift
from mosaic._accelerate.frames import SlotFrame
from mosaic._accelerate.images import fixed_axes, product, slot_perms
from mosaic._accelerate.lattice import Unsupported
from mosaic._accelerate.symmetry import Group
from mosaic._images import ImageAccumulator
from mosaic._support import Support, periodic_graph
from tests.geometry_cases import structure


def planning(c):
    i, j, s, gap = periodic_graph(c.to_ase(), 4.5)
    return Support(len(c), j, i, -s, 2), gap


class Geometry(unittest.TestCase):
    def test_action(self):
        for name, n in [
            ("diamond", 48),
            ("wrapped", 48),
            ("shear", 48),
            ("turn", 48),
            ("salt", 48),
            ("broken", 1),
            ("zig", 4),
            ("cube", 48),
        ]:
            with self.subTest(name=name):
                c = structure(name)
                g = Group(c)
                self.assertEqual(g.order, n)
                p, _ = planning(c)
                e = g.edge_permutations(p)
                for h in range(g.order):
                    np.testing.assert_array_equal(e[g.table[h]], e[h, e])
                for i in g.rep:
                    H = g.stabilizer[i]
                    r = slot_perms(p, g, i, p.orders[-1][i], H)
                    np.testing.assert_array_equal(r, g.mapping(p, p.depth, i, H))
        self.assertLess(Group(structure("subtle")).order, 48)
        with self.assertRaises(Unsupported):
            Group(structure("diamond"), cap=3)

    def test_cartesian_seeds(self):
        g = Group(structure("cube"), "proper_signs")
        self.assertEqual(g.order, 4)
        unit = g.unit
        h = next(k for k in range(4) if k != unit)
        for ops, k, fixed in [
            (np.array([unit]), 3, 3),
            (np.array([unit, h]), 2, 1),
            (np.arange(4), 1, 0),
        ]:
            frame = g.frame(ops)
            self.assertEqual(len(frame.seeds), k)
            self.assertEqual(fixed_axes(g, ops).shape[1], fixed)
            block = np.stack(
                [g.Q[b] @ frame.seeds[a] for b, a in zip(frame.op, frame.lane, strict=True)]
            )
            np.testing.assert_allclose(frame.inverse @ block, np.eye(3), atol=1e-14)
        signs = Group(structure("cube"), "signs")
        inv = np.flatnonzero(np.all(signs.Q == -np.eye(3), axis=(1, 2)))[0]
        self.assertEqual(len(signs.frame(np.array([signs.unit, inv])).seeds), 3)

    def test_dual(self):
        rng = np.random.default_rng(11713)
        for name, law in [
            ("diamond", "metric"),
            ("wrapped", "metric"),
            ("turn", "metric"),
            ("shear", "proper_signs"),
            ("diamond", "proper_axes"),
            ("cube", "proper_axes"),
            ("broken", "metric"),
        ]:
            c = structure(name)
            g = Group(c, law)
            p, _ = planning(c)
            exact = ImageAccumulator(p, "cpu")
            reduced = ImageAccumulator(p, "cpu")
            for i in g.rep:
                f = SlotFrame(g, p, 2, i)
                # Make an arbitrary intertwiner with two scalars and one polar vector.
                sectors = [(2, 0), (1, 1)]
                noise = torch.tensor(rng.normal(size=(f.size, 3, 5)))
                X = torch.zeros_like(noise)
                H = g.stabilizer[i]
                for op, perm in zip(H, g.mapping(p, 2, i, H), strict=True):
                    q = torch.as_tensor(g.Q[op])
                    x = q @ noise
                    x[:, :, 2:] = x[:, :, 2:] @ q.T
                    X[perm] += x / len(H)
                sample = f.sample(X[f.rep])
                ref = f.expand(f.recover(sample, sectors), sectors)
                torch.testing.assert_close(ref, X, atol=1e-13, rtol=0)
                f.deposit(reduced, sample, X, 3)
                for j, v in f.receivers(X, sectors):
                    product(exact, p.orders[2][j], v, v, tile=5)
            g.average(p, reduced.grid)
            torch.testing.assert_close(exact.grid, reduced.grid, atol=1e-12, rtol=0)

    def test_signed_cover(self):
        a = structure("diamond").to_ase().repeat((2, 1, 1))
        masses = a.get_masses()
        masses[0] += 0.25
        a.set_masses(masses)
        from mosaic import Crystal

        c = Crystal.from_ase(a)
        p, _ = planning(c)
        cv, small = check_cover(c, p, planning)
        self.assertEqual(cv.m, 2)
        self.assertFalse(cv.same_mass)
        meta = {"energy_eV": 3.0, "engine": "fixture"}
        Z = np.zeros((3, 6, 6))
        Z[0, :3, 3:] = np.array([[1.0, 3.0, 2.0], [0, 4.0, 1.0], [-1.0, 1.0, 2.0]])
        Z[-1] = Z[0].T
        shifts = np.array([[0, 0, -1], [0, 0, 0], [0, 0, 1]])
        fc = IFCs(small, shifts, Z, meta, np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]]))
        big = lift(c, p, {}, cv, fc)
        self.assertEqual(big.metadata["energy_eV"], 6.0)
        self.assertEqual(len(list(big.iter_blocks())), 4)
        for i, j, r, b in big.iter_blocks():
            primitive = np.asarray(r) @ cv.W + cv.b[j] - cv.b[i]
            ix = int(np.flatnonzero((shifts == primitive).all(1))[0])
            np.testing.assert_array_equal(
                b, Z[ix, 3 * cv.rep[i] : 3 * cv.rep[i] + 3, 3 * cv.rep[j] : 3 * cv.rep[j] + 3]
            )

    def test_wrong_cocycle(self):
        from mosaic._accelerate.lattice import table_for

        g = Group(structure("wrapped"))
        b = g.b.copy()
        b[g.unit, 1, 0] += 1
        with self.assertRaises(ArithmeticError):
            table_for(g.W, g.pi, b)


if __name__ == "__main__":
    unittest.main()
