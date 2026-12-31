"""CPU product-rule contractions, including unaveraged mixed derivatives."""

import importlib.util
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from mosaic import Crystal, calculate, load_backend, validate


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class SplitProduct(unittest.TestCase):
    def setUp(self):
        import torch

        from mosaic._accelerate.mace_edges import Layout

        # Nontrivial strides within a vector path, repeated input irrep and
        # different independent radial and angular variations in all directions.
        self.plan = Layout(4, 9, 128, ((0, 1, 0, 1), (1, 4, 1, 4), (1, 4, 4, 9)))
        gen = torch.Generator().manual_seed(9876)

        def rnd(*s):
            return torch.randn(3, *s, generator=gen, dtype=torch.float64)[1:]

        self.args = rnd(512), rnd(1152), rnd(384), rnd(3, 384), rnd(4, 4, 9)

    def reference(self):
        """Differentiate the unsplit trilinear form using native autograd."""
        import torch

        x, g, w, dw, maps = self.args
        ns = len(x)
        r = x.new_zeros(3)

        def message(z, sender):
            a = maps[:, 0] + torch.einsum("eauv,a->euv", maps[:, 1:], z)
            weight = (w + torch.einsum("eac,a->ec", dw, z)).view(ns, 3, 128)
            values = []
            for i, (u, U, v, V) in enumerate(self.plan.paths):
                m = sender[:, 128 * u : 128 * U].reshape(ns, 128, U - u)
                values.append((m @ a[:, u:U, v:V]) * weight[:, i, :, None])
            return torch.cat([t.flatten(1) for t in values], 1)

        sender = x.requires_grad_()
        J = []
        B = []
        for z in torch.eye(3, dtype=r.dtype):
            _, j = torch.autograd.functional.jvp(
                lambda q: message(q, sender), r, z, create_graph=True
            )
            J.append(j.detach())
            B.append(torch.autograd.grad(j, sender, g)[0])
        sender.requires_grad_(False)
        K = torch.autograd.functional.hessian(lambda q: (message(q, x) * g).sum(), r)
        return torch.stack(J, 1), torch.stack(B, 1), K

    def test_mixed_orders(self):
        import torch

        from mosaic._accelerate import cpu, mace_edges

        ref = self.reference()
        contracts = [mace_edges.contract]
        if cpu.library() is not None:
            contracts.append(cpu.split)
        for run in contracts:
            with self.subTest(contract=run.__name__):
                j, b, L = run(self.plan, *self.args, mixed=True)
                for actual, expected in zip((j, b, (L + L.mT).sum(0)), ref, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-11)
                self.assertGreater((L - L.mT).abs().max().item(), 1.0)
                self.assertGreater((L.sum(0) - ref[2]).abs().max().item(), 1.0)
                self.assertGreater(b.abs().max().item(), 1.0)
                j0, b0, L0 = run(self.plan, *self.args, mixed=False)
                self.assertIsNone(b0)
                torch.testing.assert_close(j0, j)
                torch.testing.assert_close(L0, L)

    def test_guard(self):
        import torch

        from mosaic._accelerate import cpu

        x, g, w, dw, maps = self.args
        self.assertGreater(x.storage_offset(), 0)
        for invalid in (x[0:1], x.t(), x.float(), x.detach().requires_grad_(), x._neg_view()):
            with self.subTest(strides=invalid.stride()), self.assertRaises(ValueError):
                cpu.split(self.plan, invalid, g, w, dw, maps, mixed=True)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            cpu._pointers((x, torch.float64, x.shape), (x[1:], torch.float64, x[1:].shape))
        if cpu.library() is None:
            return
        broken = replace(self.plan, paths=(*self.plan.paths[:2], (1, 4, 3, 9)))
        with self.assertRaises(ArithmeticError):
            cpu.split(broken, *self.args, mixed=True)
        x[0, 0] = float("nan")
        with self.assertRaises(ArithmeticError):
            cpu.split(self.plan, *self.args, mixed=True)

    def test_no_opaque_or_partially_covered_maps(self):
        from mosaic._accelerate import Unsupported, mace_edges

        ir = SimpleNamespace(dim=1)
        path = SimpleNamespace(
            i_in1=0,
            i_in2=0,
            i_out=0,
            connection_mode="uvu",
            has_weight=True,
            path_shape=(128, 1),
            path_weight=1.0,
        )
        tp = SimpleNamespace(
            irreps_in1=[(128, ir)],
            irreps_in2=[(1, ir)],
            irreps_out=[(128, ir)],
            weight_numel=128,
            internal_weights=False,
            shared_weights=False,
            instructions=[path],
        )
        self.assertEqual(mace_edges.layout(tp).paths, ((0, 1, 0, 1),))
        for key, value in (
            ("shared_weights", True),
            ("weight_numel", 129),
            ("instructions", []),
            ("irreps_in1", [(128, ir)] * 2),
        ):
            with self.subTest(field=key), self.assertRaises(Unsupported):
                mace_edges.layout(SimpleNamespace(**(vars(tp) | {key: value})))
        path.connection_mode = "uvw"
        with self.assertRaises(Unsupported):
            mace_edges.layout(tp)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_MACE") == "1", "opt in to MACE-OMAT")
class RealDensity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ase import Atoms

        cls.a = Atoms(
            "CuZn",
            positions=[[0.0, 0.0, 0.0], [0.12, 5.03, -0.09]],
            cell=[4.12, 20.0, 17.0],
            pbc=True,
        )
        cls.net = load_backend("mace", tile=3)

    def test_original_energy_and_both_layers(self):
        import torch

        from mosaic import _omat
        from mosaic._accelerate import cpu, mace_edges, mace_sites
        from mosaic._accelerate.mace_projection import Batch, compose
        from mosaic._trained import default_dtype

        c = Crystal.from_ase(self.a)
        net = self.net
        p, _ = net._support(c)
        self.assertIsNone(_omat.ineligible(net, p))
        types = torch.tensor([net.species[z] for z in c.numbers])
        plan = mace_edges.prepare(net, p)
        plans = [plan]
        if cpu.library() is not None:
            plans.append(replace(plan, contraction=cpu.split))
            plans.append(replace(plan, contraction=cpu.split, transport=mace_edges.links))
            plans.append(replace(plans[-1], grouped_links=True))
        ordinary = calculate(self.a, net)
        with default_dtype(torch.float64), torch.no_grad():
            control = _omat.MaceJet(net, c, types, p, cuda=False)
            for split in plans:
                jet = _omat.MaceJet(
                    net, c, types, p, cuda=False, split=split, elemental=mace_sites.GroupedElement
                )
                torch.testing.assert_close(control.K, jet.K, rtol=0, atol=1e-10)
                for wide, new in zip(control.layers, jet.layers, strict=True):
                    for name in ("J", "D", "B", "hess", "az", "d"):
                        torch.testing.assert_close(
                            getattr(wide, name), getattr(new, name), rtol=0, atol=1e-10
                        )
                projected = compose(net.model.interactions[0], 4)
                for batches in ((Batch(4), Batch(4)), (Batch(4), None), (projected, None)):
                    r, b = _omat.images(jet, p, 3, 128, False, site_batches=batches)
                    np.testing.assert_array_equal(ordinary.R, r)
                    np.testing.assert_allclose(ordinary.B, b, rtol=0, atol=1e-10)
        ref = validate(ordinary, net, method="direct")
        self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1e-8)

    def test_grouped_unequal_receivers_with_repulsion(self):
        from unittest.mock import patch

        import torch
        from ase import Atoms

        from mosaic import _omat
        from mosaic._accelerate import mace_edges, mace_sites
        from mosaic._accelerate.mace_projection import Batch, compose

        # A short contact, two different elements and unequal endpoints.
        # The central sites of each element have equal support lengths.
        x = np.arange(10) * 3.5
        x[0] += 1.675
        pos = np.column_stack((x, np.sin(x) / 10, np.cos(x) / 7))
        a = Atoms("CuZn" * 5, positions=pos, cell=[49.0, 16.0, 17.0], pbc=True)
        observed = [[], []]
        factors = mace_sites.factors

        def record(jet, layer, ids, msg, rho, skip, **kwargs):
            observed[layer.k].append(len(ids))
            if not layer.k:
                self.assertEqual(len(set(a.numbers[ids])), 1)
            result = factors(jet, layer, ids, msg, rho, skip, **kwargs)
            for j, i in enumerate(ids):
                want = _omat.site(jet, layer, i, msg[j], rho[j], skip[i] if layer.k else None, None)
                for u, v in zip(result, want, strict=True):
                    torch.testing.assert_close(u[j], v, rtol=0, atol=1e-10)
            return result

        def grouped(net, p, numbers):
            return (
                mace_edges.prepare(net, p),
                (compose(net.model.interactions[0], 4), Batch(4)),
                {"edge_derivatives": "torch", "site_batch": 4},
            )

        with (
            patch.object(mace_edges, "select", grouped),
            patch.object(mace_sites, "factors", record),
        ):
            fc = calculate(a, self.net)
        self.assertEqual(fc.metadata["site_batch"], 4)
        self.assertTrue(all(max(widths) > 1 and sum(widths) == len(a) for widths in observed))
        self.assertLess(
            validate(fc, self.net, method="direct")["max_abs"]["image_blocks_eV_A2"], 1e-8
        )
        with self.assertRaisesRegex(ValueError, "one-hot"):
            _omat.species_indices(torch.tensor([[1.0, 1e-30]], dtype=torch.float64))

    def test_composition_requires_exact_channel_order(self):
        from unittest.mock import patch

        from mosaic._accelerate import Unsupported
        from mosaic._accelerate.mace_projection import compose

        layer = self.net.model.interactions[0]
        op = layer.linear
        self.assertEqual(len(compose(layer, 4).scales), 4)
        for field, value in (
            ("irreps_in", op.irreps_in[::-1]),
            ("instructions", op.instructions[::-1]),
            ("internal_weights", False),
        ):
            with (
                self.subTest(field=field),
                patch.object(op, field, value),
                self.assertRaises(Unsupported),
            ):
                compose(layer, 4)
