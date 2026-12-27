"""Independently prescribed signed graphs. No weights or false nearest-image assumptions."""

import unittest
from importlib.util import find_spec
from typing import ClassVar

if any(find_spec(name) is None for name in ["torch", "ase"]):
    raise unittest.SkipTest("requires torch, ase")

import numpy as np
import torch

from mosaic import Crystal
from mosaic._support import Support
from mosaic.incremental import Frame, Unsupported, affected, detect
from mosaic.incremental.changes import identities
from mosaic.incremental.jets import First, incidence, payload
from mosaic.incremental.masked import _MaceMask
from mosaic.incremental.terms import Binding, Term, existing, export, update


class Model:
    species: ClassVar = {14: 0, 32: 1}
    edges: ClassVar = [(1, 0, 0), (1, 0, 1), (0, 2, -2), (2, 3, 0), (4, 2, 0)]
    depth = 2

    def _support(self, c):
        src, dst, sx = np.asarray(self.edges, dtype=np.int64).T
        vec = np.column_stack((sx, np.zeros((len(sx), 2), np.int64)))
        return Support(len(c), src, dst, vec, self.depth, allow_empty_receivers=True), 0.125


def sample(n=5, move=None):
    pos = np.arange(n * 3, dtype=float).reshape(n, 3)
    if move is not None:
        pos[move, 1] = np.nextafter(pos[move, 1], np.inf)
    return Crystal(np.eye(3) * 20, pos, np.full(n, 14), np.full(n, 28.0))


class Changes(unittest.TestCase):
    def setUp(self):
        self.net = Model()
        self.a = Frame(self.net, sample())

    def test_directed(self):
        impact = affected(self.a, Frame(self.net, sample(move=1)))
        self.assertEqual(impact.forward, ({1}, {0, 1}, {0, 1, 2}))
        self.assertEqual(impact.reverse[2], set())
        self.assertIn(4, impact.reverse[1])  # clean hidden sender, dirty consumer
        self.assertNotIn(3, impact.reverse[1])
        self.assertEqual(impact.changes.moved, {1})
        self.assertEqual(impact.inserted_edges + impact.deleted_edges, 0)
        self.assertCountEqual(self.a.incoming[0], [(1, 0, 0, 0), (1, -1, 0, 0)])
        slots = set(map(tuple, self.a.slots(2)))
        self.assertIn((1, 2, 0, 0), slots)
        self.assertIn((1, 1, 0, 0), slots)

    def test_changed_label_same_degree(self):
        self.net.edges = [(1, 0, -1), *self.net.edges[:1], *self.net.edges[2:]]
        b = Frame(self.net, sample())
        impact = affected(self.a, b)
        self.assertEqual(impact.forward, (set(), {0}, {0, 2}))
        self.assertEqual((impact.inserted_edges, impact.deleted_edges), (1, 1))
        self.assertEqual(impact.edge_receivers, {0})
        self.assertFalse(Binding(self.a).matches(b))
        with self.assertRaises(ValueError):
            Binding(self.a).table(b)
        self.net.edges = list(reversed(Model.edges))
        self.assertFalse(affected(self.a, Frame(self.net, sample())).roots)

    def test_order_identity_and_count(self):
        ids = np.arange(5) + 2**40
        a = sample()
        ix = np.array([4, 0, 1, 2])
        b = Crystal(a.cell, a.positions[ix], a.numbers[ix], a.masses[ix])
        ch = detect(a, b, old_ids=ids, new_ids=ids[ix])
        self.assertEqual(ch.inputs, {int(ids[3])})
        self.assertFalse(ch.moved)
        with self.assertRaises(Unsupported):
            detect(a, b)
        for invalid in ([1, 1], [0, False], [0, -1], [1.0, 2], [1, 2**63], [0]):
            with self.assertRaises(ValueError):
                identities(2, invalid)
        self.assertEqual(identities(2, [np.uint64(2**63 - 1), 2]), (2**63 - 1, 2))

    def test_isotope_and_lattice(self):
        a = sample()
        b = Crystal(a.cell, a.positions, a.numbers, a.masses + 1)
        impact = affected(self.a, Frame(self.net, b))
        self.assertFalse(impact.roots)
        self.assertEqual(len(impact.changes.masses), len(a))
        d = Crystal(a.cell * 1.001, a.positions, a.numbers, a.masses)
        self.assertTrue(detect(a, d).lattice)
        with self.assertRaises(Unsupported):
            affected(self.a, Frame(self.net, d))

    def test_repeated_edge(self):
        self.net.edges = [*self.net.edges, self.net.edges[0]]
        with self.assertRaisesRegex(ValueError, "duplicate signed edge"):
            Frame(self.net, sample())


class TensorTests(unittest.TestCase):
    def test_mask_scales_offset_pair_and_final_curvature(self):
        class Readout:
            def atomic_energies_fn(self, attrs):
                return 3.0 * attrs

            def scale_shift(self, values, heads):
                return -2.5 * values + 7.0

        w = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
        attrs = torch.tensor([[2.0], [4.0], [1.0]], dtype=w.dtype)
        model = Readout()
        masked = _MaceMask(model, w)
        heads = torch.zeros(3, dtype=torch.long)

        def energy(x, branch):
            # Site one has no readout weight but supplies a participating site.
            r = x - x.roll(1)
            early, final, pair = r, r**3, r**2
            raw = branch.atomic_energies_fn(attrs)[:, 0]
            return raw + branch.scale_shift(early + final + pair, heads)

        x = w.new_tensor([0.3, -1.2, 0.7], requires_grad=True)
        target = lambda z: energy(z, model)[[0, 2]].sum()
        observed = lambda z: energy(z, masked).sum()
        self.assertEqual(float(energy(x, masked)[1].detach()), 0.0)
        self.assertEqual(float(observed(x).detach()), float(target(x).detach()))
        for derivative in (torch.autograd.functional.jacobian, torch.autograd.functional.hessian):
            found = derivative(observed, x)
            torch.testing.assert_close(found, derivative(target, x), rtol=0.0, atol=1.0e-14)
            self.assertGreater(float(found[1].abs().max()), 0.1)

    def test_free_channels(self):
        rng = np.random.default_rng(140061)
        c = 8
        for d in (1, 2, 4, 6):
            w = 3 * d
            slots = tuple((1, i, 0, 0) for i in range(d))
            draw = lambda *s: torch.tensor(rng.normal(size=s))
            value, grad, h = draw(c), draw(w, c), draw(w, w, c)
            h = h + h.transpose(0, 1)
            stored = First.make(slots, value, grad, h)
            self.assertEqual(stored.bytes, payload(d, c))
            T = incidence(d)
            torch.testing.assert_close(
                T @ torch.ones(w + 3, dtype=h.dtype), torch.zeros(w, dtype=h.dtype)
            )
            for a in (draw(c), draw(c)):
                torch.testing.assert_close(stored.curvature(a), h @ a, rtol=0, atol=1.0e-13)
            h[0, 1, 0] += 0.01
            with self.assertRaises(ArithmeticError):
                First.make(slots, value, grad, h)
            h[0, 1, 0] = torch.nan
            with self.assertRaises(ArithmeticError):
                First.make(slots, value, grad, h)

    def test_same_site_different_images(self):
        model = Model()
        model.depth, model.edges = 1, [(0, 0, -1)]
        a = Frame(model, sample(1), [2**40])
        u = a.ids[0]

        def spring(image, scale):
            diag = scale * np.diag([2.0, 3.0, 4.0])
            h = np.array([[diag, -diag], [-diag, diag]])
            slots = np.array([[u, 0, 0, 0], [u, image, 0, 0]])
            return {u: Term(slots, 1.0, np.zeros((2, 3)), h)}

        old = spring(1, 1.0)
        plan = Binding(a, old)
        table, _ = plan.assemble(a, old)
        out = export(table, {})
        np.testing.assert_array_equal(out.R[:, 0], [-1, 0, 1])
        np.testing.assert_allclose(out.hessian([0.25, 0.0, 0.0]), np.diag([4.0, 6.0, 8.0]))
        np.testing.assert_array_equal(out.hessian([0.0, 0.0, 0.0]), np.zeros((3, 3)))
        base = existing(a, out, plan)
        model.edges = [(0, 0, -2)]
        b = Frame(model, sample(1), [u])
        new = spring(2, 3.0)
        fresh, audit = update(a, b, base, old, new, {u}, plan)
        np.testing.assert_array_equal(export(fresh, {}).R[:, 0], [-2, 0, 2])
        self.assertEqual(audit["removed"], 2)
        self.assertEqual(audit["removed_residual"], 0.0)
        with self.assertRaisesRegex(ArithmeticError, "uncancelled"):
            update(a, b, base, spring(1, 0.5), new, {u}, plan)
        with self.assertRaisesRegex(ValueError, "missing side"):
            update(a, b, base, {}, new, {u}, plan)
        with self.assertRaises(ArithmeticError):
            plan.assemble(a, new)


if __name__ == "__main__":
    unittest.main()
