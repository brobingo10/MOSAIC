"""Fixed-dual bond derivatives and exact group actions on evaluated images."""

import os
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

if not find_spec("torch"):
    raise unittest.SkipTest("requires torch")

import torch

from mosaic import Crystal, IFCs, _omat
from mosaic._accelerate import Unsupported
from mosaic._accelerate.joint import geometry_gradient, joint_geometry


class FixedDual(unittest.TestCase):
    def check_split(self, device):
        # Each edge has a vector feature, a radial multiplier and a density
        # term. The pair energy first sums repeated destinations.
        gen = torch.Generator(device=device).manual_seed(354)

        def draw(*dims):
            return torch.randn(*dims, generator=gen, dtype=torch.float64, device=device)

        dst = torch.tensor([1, 0, 1, 1], device=device)
        r, h = draw(4, 3).requires_grad_(), draw(4, 3).requires_grad_()
        a, d, b = draw(4, 3), draw(4, 1), draw(2)

        def terms(x):
            norm = x.square().sum(1, keepdim=True)
            pair = x.new_zeros(2).index_add(0, dst, x[:, 0] ** 4)
            return x.sin(), norm.cos(), norm.tanh(), pair

        def energy(x, sender):
            u, w, rho, pair = terms(x)
            return (a * u * sender * w).sum() + (d * rho).sum() + b @ pair

        def blocks(hessian):
            return hessian.diagonal(dim1=0, dim2=2).movedim(-1, 0)

        full = torch.autograd.functional.hessian(energy, (r, h))
        ref, mixed = map(blocks, full[0])
        gradient = torch.autograd.grad(energy(r, h), r)[0]
        u, w, rho, pair = terms(r)
        jet = joint_geometry(
            r,
            [u * h * w, rho],
            [a.requires_grad_(), d.requires_grad_()],
            [h],
            constant=[(pair, b)],
            batched=device == "cpu",
        )
        torch.testing.assert_close(jet.curvature, ref, atol=1e-12, rtol=0)
        torch.testing.assert_close(jet.mixed[0], mixed, atol=1e-12, rtol=0)
        # Hold the accumulated adjoints fixed. The narrow graph lacks the
        # two ordered angular-radial terms. Neither can be discarded.
        for probe in (_omat.grouped_grad, _omat.ordinary):
            u, w, rho, pair = terms(r)
            weights = (a * h * w, (a * h * u).sum(1, keepdim=True), d)
            leaves = tuple(t.detach().requires_grad_() for t in weights)
            g = geometry_gradient(r, (u, w, rho), leaves, constant=[(pair, b)], strict=True)
            torch.testing.assert_close(g, gradient, atol=1e-12, rtol=0)
            du, dw, drho, k = probe(g, (*leaves, r))
            torch.testing.assert_close(drho, jet.jacobians[1])
            cross = (du * (a * h)[:, None]).sum(-1, keepdim=True) @ dw.mT
            self.assertGreater(float((cross - cross.mT).detach().abs().max()), 1e-4)
            torch.testing.assert_close(k + cross + cross.mT, ref, atol=1e-12, rtol=0)

    def test_cpu(self):
        self.check_split("cpu")

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_CUDA") == "1", "opt in to CUDA")
    def test_cuda(self):
        self.check_split("cuda")

    def test_reject_invalid_duals_before_batching(self):
        r = torch.ones(4, 3, dtype=torch.float64, requires_grad=True)
        a = torch.ones_like(r, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "private row"):
            geometry_gradient(r, [r.sum(0)], [a[0].detach().requires_grad_()], strict=True)
        for dual in (a + r, r, a.float().detach().requires_grad_()):
            with self.assertRaisesRegex(ValueError, "independent"):
                geometry_gradient(r, [r.sin()], [dual], strict=True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            geometry_gradient(r, [r.sin()], [a], constant=[(r.square(), a)], strict=True)

    def test_disconnected_path_and_valid_structural_zero(self):
        r = torch.ones(4, 3, dtype=torch.float64, requires_grad=True)
        a = torch.ones_like(r, requires_grad=True)
        x = torch.ones_like(r, requires_grad=True)
        for probe in (_omat.grouped_grad, _omat.ordinary):
            with self.assertRaises(RuntimeError):
                probe(r.square(), (r, x))
            with self.assertRaises(RuntimeError):
                geometry_gradient(r, [x.sin()], [a], strict=True)
        # Independent intercept slots and zero curvature are valid for the
        # affine tape, even when a disconnected split path would be an error.
        dual = torch.ones(5, 3, dtype=r.dtype, requires_grad=True)
        jet = joint_geometry(r, [torch.cat((x[:1], r))], [dual])
        self.assertFalse(jet.curvature.any())
        self.assertFalse(jet.jacobians[0][0].any())
        expected = torch.eye(3, dtype=r.dtype).expand(4, 3, 3)
        torch.testing.assert_close(jet.jacobians[0][1:], expected)

    def test_mixed_derivative_is_per_gathered_occurrence(self):
        # Two occurrences of each sender have different receiving adjoints.
        # The gather is independent of r, even though x is a non-leaf.
        src = torch.tensor([0, 1, 0, 1])
        dst = torch.tensor([0, 0, 1, 1])
        r = (torch.arange(12, dtype=torch.float64).view(4, 3) / 7).requires_grad_()
        x = r.new_tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)[src]
        m, rho = x * r.sin(), r.square().sum(1, keepdim=True)
        total = r.new_zeros(2, 3).index_add(0, dst, m)
        d = r.new_ones(2, 1).index_add(0, dst, rho)
        layer = SimpleNamespace(m=m, rho=rho, total=total, d=d)
        energy = (total / d).square().sum()
        inputs = (r, total, d)
        grads = torch.autograd.grad(energy, inputs, retain_graph=True)
        adj = dict(zip(inputs, grads, strict=True))
        dr, leaves = _omat.message_gradient((layer,), r, dst, None, adj)
        j, density, k, mixed = _omat.grouped_grad(dr, (*leaves, r, x))
        a, b = adj[total][dst], adj[d][dst]
        torch.testing.assert_close(j, (x * r.cos()).diag_embed())
        torch.testing.assert_close(density, 2 * r[:, :, None])
        torch.testing.assert_close(k, (2 * b - a * m).diag_embed())
        torch.testing.assert_close(mixed, (a * r.cos()).diag_embed())


@unittest.skipUnless(find_spec("ase") and find_spec("matscipy"), "requires ase and matscipy")
class EvaluatedEdges(unittest.TestCase):
    @staticmethod
    def support(c):
        from mosaic._support import Support, periodic_graph

        i, j, shift, gap = periodic_graph(c.to_ase(), 6.0)
        return Support(len(c), j, i, -shift, 2), gap

    def test_proper_actions_recheck_bonds(self):
        from mosaic._accelerate.symmetry import Group

        for z, order in ((2.0**-51, 2), (2.0**-49, 4)):
            c = Crystal(
                np.diag([4, 5, 5.125]),
                [[-2.5, 0, 0], [2.5, 0, 0], [2.625 + z, 2.5, 0], [1.375 - z, 2.5, 0]],
                [14, 14, 6, 6],
                [28, 28, 12, 12],
            )
            p, _ = self.support(c)
            candidate = Group(c, "proper_axes")
            self.assertEqual(candidate.order, 4)
            g, maps, r = candidate.evaluated_edges(c, p)
            self.assertEqual(g.order, order)
            np.testing.assert_array_equal(maps, g.edge_permutations(p))
            for op, q in enumerate(g.Q):
                np.testing.assert_array_equal(r[maps[op]], r @ q.T)
                np.testing.assert_array_equal(maps[g.table[op]], maps[op, maps])

    def test_wrapped_slots_species_and_diagonal_kernel(self):
        from mosaic._accelerate.mace_symmetry import Layout
        from mosaic._accelerate.symmetry import Group
        from tests.geometry_cases import structure

        c = structure("wrapped")
        p, _ = self.support(c)
        g, maps, r = Group(c, "proper_axes").evaluated_edges(c, p)
        self.assertTrue(g.b.any())
        self.assertTrue(g.Q[:, 0, 2].any())
        self.assertTrue(np.all(np.linalg.det(g.Q) == 1))
        for op, q in enumerate(g.Q):
            np.testing.assert_array_equal(r[maps[op]], r @ q.T)
            for i in g.rep:
                slots = g.mapping(p, p.depth, i, [op])[0]
                np.testing.assert_array_equal(np.sort(slots), np.arange(len(slots)))
        with self.assertRaisesRegex(Unsupported, "diagonal signs"):
            Layout(c, p, g)
        other = Crystal(c.cell, c.positions, [14, 6], c.masses)
        with self.assertRaisesRegex(Unsupported, "species"):
            g.evaluated_edges(other, p)
        self.assertLess(Group(structure("subtle"), "proper_axes").order, g.order)
        broken = structure("broken")
        with self.assertRaises(Unsupported):
            Group(broken, "proper_axes").evaluated_edges(broken, self.support(broken)[0])

    def test_cover_vectors_are_independent_of_budget(self):
        from mosaic._accelerate.cover import check_cover

        z = 2.0**-51
        c = Crystal(
            np.diag([8, 5.25, 5.125]),
            [[-2.5, 0, 0], [1.5, 0, 0], [2.625 + z, 2.5, 0], [-1.375 + z, 2.5, 0]],
            [14, 14, 6, 6],
            [28, 28, 12, 12],
        )
        p, _ = self.support(c)
        self.assertEqual(check_cover(c, p, self.support)[0].m, 2)
        with self.assertRaisesRegex(Unsupported, "translated receiver"):
            check_cover(c, p, self.support, verify_vectors=True)

    def test_lift_restores_both_orders_and_original_masses(self):
        from mosaic._accelerate.cover import check_cover, lift

        c = Crystal(np.diag([4.125, 18, 18]), [[0, 0, 0], [6.1875, 0, 0]], [14, 14], [28, 29])
        p, _ = self.support(c)
        cv, little = check_cover(c, p, self.support, verify_vectors=True)
        self.assertFalse(cv.same_mass)
        r = np.eye(3, dtype=int)[np.argmin(np.linalg.norm(little.cell, axis=1))]
        block = np.arange(9).reshape(3, 3)
        fc = IFCs(
            little,
            np.stack([-r, r * 0, r]),
            np.stack([block, block * 0, block.T]),
            {"energy_eV": 0.5, "engine": "control"},
            np.zeros((1, 3)),
        )
        result = lift(c, p, {}, cv, fc)
        np.testing.assert_array_equal(result.crystal.masses, c.masses)
        self.assertEqual(result.metadata["energy_eV"], 1)
        self.assertEqual(len(list(result.iter_blocks())), 4)
        for i, j, shift, value in result.iter_blocks():
            t = shift @ cv.W + cv.b[j] - cv.b[i]
            idx = np.flatnonzero(np.all(fc.R == t, axis=1))
            np.testing.assert_array_equal(value, fc.B[idx.item()])
