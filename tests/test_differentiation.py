"""Synthetic controls for reuse, channel grouping and eligibility failures."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ["torch", "ase", "e3nn"]):
    raise unittest.SkipTest("requires torch, ase, e3nn")

import torch

from mosaic._accelerate.angular import Packed, path_layout, signs
from mosaic._accelerate.joint import joint_geometry
from mosaic._accelerate.lattice import Unsupported

# The MACE extra pins e3nn 0.4.4, whose bundled o3 constants contain slices.
with torch.serialization.safe_globals([slice]):
    from e3nn import o3


class Joint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(721)

    def test_independent_derivatives(self):
        n = 7

        def inputs(d):
            return torch.randn(n, d, dtype=torch.float64, requires_grad=True)

        r = inputs(3)
        states = [inputs(3) for _ in range(3)]
        duals = [inputs(4) for _ in states]

        def fn(x, h):
            return torch.cat([x.sin() * h, ((x * x).sum(-1, keepdim=True))], dim=-1)

        def pair(x):
            return x[:, 0] ** 3 - 2 * x[:, 1] ** 2

        outputs = [fn(r, h) for h in states]
        frozen = torch.linspace(0.1, 0.7, n, dtype=r.dtype)
        jet = joint_geometry(r, outputs, duals, states, constant=[(pair(r), frozen)], retain=True)
        split = joint_geometry(
            r, outputs, duals, states, constant=[(pair(r), frozen)], batched=False
        )
        torch.testing.assert_close(jet.curvature, split.curvature)
        for i in range(n):

            def f(x, h, a, i=i):
                return (fn(x.expand_as(h), h) * a).sum() + frozen[i] * (x[0] ** 3 - 2 * x[1] ** 2)

            h = torch.stack([v[i] for v in states])
            a = torch.stack([v[i] for v in duals])
            H = torch.autograd.functional.hessian(f, (r[i], h, a))
            torch.testing.assert_close(H[0][0], jet.curvature[i])
            for k in range(3):
                torch.testing.assert_close(H[0][1][:, k], jet.mixed[k][i])
                torch.testing.assert_close(H[0][2][:, k], jet.jacobians[k][i])
        with self.assertRaises(ValueError):
            joint_geometry(r, outputs, [duals[0]] * 3, states)

    def test_zero_and_cross_edge_failure(self):
        r = torch.tensor(
            [[0.1, 0.3, 0.4], [0.8, 0.2, 0.1]], dtype=torch.float64, requires_grad=True
        )
        a = torch.ones_like(r, requires_grad=True)
        jet = joint_geometry(r, [r.new_ones(r.shape)], [a])
        self.assertFalse(torch.any(jet.curvature))
        # A shared row seed silently aliases if the supposed independent
        # messages read one another's geometry. The diagonal is not the sum.
        x = (r + r.flip(0)) ** 2
        invalid = joint_geometry(r, [x], [a])
        self.assertGreater(float((invalid.curvature[0] - 4 * torch.eye(3)).abs().max()), 1.0)

    def test_sign_characters(self):
        x = torch.randn((25, 3), dtype=torch.float64)
        for l in range(6):
            y = o3.spherical_harmonics(l, x, normalize=True)
            for q in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
                z = o3.spherical_harmonics(l, x * torch.tensor(q), normalize=True)
                torch.testing.assert_close(z, y * torch.tensor(signs(l, q)), atol=1e-13, rtol=0)

    def test_arbitrary_multiplicity(self):
        tp = o3.TensorProduct(
            "1x2e+4x1o",
            "1x1o+1x0e",
            "1x1o+4x1o+1x2e",
            [(0, 0, 0, "uvu", True), (1, 1, 1, "uvu", True), (0, 1, 2, "uvu", True)],
            internal_weights=False,
            shared_weights=False,
        ).double()
        z = torch.randn((6, tp.irreps_in2.dim), dtype=torch.float64)
        w = torch.randn((6, tp.weight_numel), dtype=torch.float64)
        x = torch.randn((6, 17, tp.irreps_in1.dim), dtype=torch.float64)
        op = Packed(tp, z, w)
        self.assertEqual(op.probes, 5)
        torch.testing.assert_close(op.apply(x), tp(x, z[:, None], w[:, None]), atol=1e-13, rtol=0)
        bad = o3.FullyConnectedTensorProduct("1x1o", "1x1o", "1x0e")
        with self.assertRaises(Unsupported):
            path_layout(bad)
