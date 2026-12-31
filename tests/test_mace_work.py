"""Tiled work bounds and exact image actions away from the original sizes."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def ring(n):
    from ase import Atoms

    # The least frequent species is not at index zero. Reflection about it
    # permutes the other sites and requires shifts for some, but not all, rows.
    a = Atoms(
        numbers=np.full(n, 29),
        positions=np.arange(n)[:, None] * [4.25, 0, 0] + [0.25, 0.5, 1.0],
        cell=[4.25 * n, 12, 13],
        pbc=True,
    )
    a.numbers[n // 3] = 30
    return a


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class Work(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("e3nn"), "requires e3nn")
    def test_unfilled_channel_probe_and_both_mixed_orders(self):
        import torch
        from e3nn import o3

        from mosaic._accelerate import mace_edges

        def angular(c, reverse):
            paths = [(0, 0, 0, "uvu", True), (1, 1, 1, "uvu", True)]
            return o3.TensorProduct(
                f"{c}x0e + {c}x1o",
                "1x0e + 1x1o",
                f"{c}x0e + {c}x0e",
                paths[::-1] if reverse else paths,
                internal_weights=False,
                shared_weights=False,
            ).double()

        rng = torch.Generator().manual_seed(3319)

        def draw(*dims):
            return torch.randn(*dims, generator=rng, dtype=torch.float64)

        def check(c, reverse):
            tp = angular(c, reverse)
            spec = mace_edges.layout(tp)
            a, da, w, dw = draw(2, 4), draw(2, 3, 4), draw(2, 2 * c), draw(2, 3, 2 * c)
            x, g = draw(2, 4 * c).requires_grad_(), draw(2, 2 * c)
            coeff = mace_edges.coefficients(tp, spec, a, da)
            with patch.object(mace_edges, "_EDGE_BYTES", 128):
                tiled = mace_edges.coefficients(tp, spec, a, da)
            torch.testing.assert_close(tiled, coeff)
            j, b, h = mace_edges.contract(spec, x, g, w, dw, coeff, mixed=True)

            def message(z):
                return tp(x, a + z @ da, w + z @ dw)

            origin = a.new_zeros(3)
            for k, v in enumerate(torch.eye(3, dtype=a.dtype)):
                _, tangent = torch.autograd.functional.jvp(message, origin, v, create_graph=True)
                grad = torch.autograd.grad(tangent, x, g)[0]
                torch.testing.assert_close(j[:, k], tangent)
                torch.testing.assert_close(b[:, k], grad)
            exact = torch.autograd.functional.hessian(lambda z: (message(z) * g).sum(), origin)
            torch.testing.assert_close((h + h.mT).sum(0), exact)

        # Four independent components need one, two or four groups.
        for c, reverse in ((7, False), (3, True), (1, False)):
            with self.subTest(c=c, reverse=reverse):
                check(c, reverse)
        self.assertTrue(mace_edges.layout(angular(128, False)).compiled)
        self.assertFalse(mace_edges.layout(angular(128, True)).compiled)

    def test_probe_and_path_workspace(self):
        from dataclasses import replace

        from mosaic._accelerate import Unsupported, mace_edges
        from mosaic.gpu import _split

        base = mace_edges.Layout(1, 1, 128, ((0, 1, 0, 1),), 1)
        many = replace(base, inputs=253, outputs=239, channels=3, angular=767)
        self.assertTrue(base.compiled)
        self.assertFalse(many.compiled)
        self.assertGreater(_split.edge_workspace(100, (many, many)), _split.edge_workspace(100))
        self.assertLess(mace_edges._edge_batch(many), 1)
        net = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        with (
            patch.object(mace_edges, "layouts", return_value=(base, many)),
            self.assertRaises(Unsupported),
        ):
            mace_edges.prepare(net, None)

    @unittest.skipUnless(importlib.util.find_spec("e3nn"), "requires e3nn")
    def test_split_beyond_one_native_edge_packet(self):
        import torch
        from e3nn import o3

        from mosaic._accelerate import cpu, mace_edges

        if cpu.library() is None:
            self.skipTest("requires compiled CPU contractions")
        tp = o3.TensorProduct(
            "128x0e",
            "1x0e",
            "128x0e",
            [(0, 0, 0, "uvu", True)],
            internal_weights=False,
            shared_weights=False,
        ).double()
        plan = mace_edges.layout(tp)
        self.assertTrue(plan.compiled)
        rng = torch.Generator().manual_seed(332124)
        n = 4097

        def draw(*dims):
            return torch.randn(*dims, generator=rng, dtype=torch.float64)

        x, adj = draw(n, 128), draw(5, 128)
        dest = torch.arange(n) % len(adj)
        da, dw = draw(n, 3, 1), draw(n, 3, 128)
        lr = SimpleNamespace(
            k=1, layer=SimpleNamespace(conv_tp=tp), angular=draw(n, 1), weights=draw(n, 128)
        )
        sizes = []

        def contract(plan, x, *args, **kw):
            sizes.append(len(x))
            return cpu.split(plan, x, *args, **kw)

        split = mace_edges.Split((plan, plan), contraction=contract)
        with patch.object(mace_edges, "_probe", wraps=mace_edges._probe) as probe:
            cross = split._bond(lr, dest, adj, plan, da, dw, x)
        self.assertEqual(probe.call_count, 1)
        self.assertEqual(sum(sizes), n)
        self.assertTrue(len(sizes) > 1 and max(sizes) <= 4096)
        # With scalar paths the exact mixed terms have a direct formula.
        for lo in range(0, n, 128):
            s = slice(lo, lo + 128)
            g = adj[dest[s]]
            direct = da[s] * lr.weights[s, None] + lr.angular[s, None] * dw[s]
            torch.testing.assert_close(lr.J[s], x[s, None] * direct)
            torch.testing.assert_close(lr.B[s], g[:, None] * direct)
            term = (g * x[s])[:, None] * dw[s]
            torch.testing.assert_close(cross[s], da[s] * term.sum(-1)[:, None])

    def test_transport_charges_only_retained_layout(self):
        from mosaic._accelerate import mace_edges

        layer = mace_edges.Layout(1, 1, 128, ((0, 1, 0, 1),), 1)
        plans = (layer, layer)
        p = SimpleNamespace(
            n=4, src=np.arange(4), counts=[None, [2] * 4, [3] * 4], total=[4, 8, 12]
        )

        def cost(room):
            return mace_edges._incoming(p, plans, room)

        with (
            patch.object(mace_edges, "_stream", return_value=True),
            patch.object(mace_edges, "_reuse", return_value=True),
        ):
            self.assertEqual(cost(31), (None, False, False, 0))
            self.assertEqual(cost(32), (mace_edges.links, False, False, 32))
            tape = 8 * 2 * (4 * (4 + 128) + 4 * 128)
            extra = 24 * 128 * 8
            self.assertEqual(cost(tape), (mace_edges.links, False, True, tape))
            self.assertEqual(cost(tape + extra), (mace_edges.links, True, True, tape + extra))

    def test_occupied_panels_and_wasted_gram_area(self):
        from mosaic._accelerate import mace_edges
        from mosaic.gpu import _split

        # Same number of sites, same first-layer buckets, different
        # second-layer fill. CPU only groups the first layer.
        p = SimpleNamespace(n=36, counts=[None, [5] * 36, [172] * 36], total=[36, 180])
        kinds = np.repeat([11, 12, 13], 12)
        self.assertTrue(mace_edges._group(p, kinds, 4))
        self.assertFalse(mace_edges._group(p, np.arange(36), 4))
        self.assertTrue(_split.amortized(p, 3, 256))
        self.assertFalse(_split.amortized(p, 1, 256))
        p.counts[2][:32] = [15] * 32
        self.assertFalse(_split.amortized(p, 3, 256))
        for width in (1, 5, 6, 7, 11, 12, 13):
            kept = sum(min(width - i, 6) * (width - i) for i in range(0, width, 6))
            self.assertEqual(_split.omitted(width, 6), width**2 - kept)

    def test_large_exact_translation_and_perturbed_control(self):
        from mosaic import Crystal
        from mosaic._accelerate import Unsupported
        from mosaic._accelerate.cover import check_cover
        from mosaic._support import Support, periodic_graph

        def support(c):
            return Support(len(c), *periodic_graph(c.to_ase(), 5.0)[:3], 2), None

        a = ring(260)
        a.numbers[::2] = 29
        a.numbers[1::2] = 30
        c = Crystal.from_ase(a)
        p = support(c)[0]
        budget = 512 << 20
        cv, little = check_cover(c, p, support, work_bytes=budget)
        self.assertEqual((cv.m, len(little)), (130, 2))
        with self.assertRaisesRegex(Unsupported, "lift workspace"):
            check_cover(c, p, support, work_bytes=216 * p.length)
        a.positions[5, 0] = np.nextafter(a.positions[5, 0], np.inf)
        changed = Crystal.from_ase(a)
        with self.assertRaisesRegex(Unsupported, "no smaller exact period"):
            check_cover(changed, support(changed)[0], support, work_bytes=budget)

    def test_large_rare_anchor(self):
        from mosaic import Crystal
        from mosaic._accelerate import Unsupported, mace_symmetry
        from mosaic._accelerate.symmetry import Group
        from mosaic._support import Support, periodic_graph

        a = ring(131)
        c = Crystal.from_ase(a)
        p = Support(len(c), *periodic_graph(a, 5.0)[:3], 2)
        with self.assertRaises(Unsupported):
            Group(c, "signs", sign_checks=8 * len(c) - 1)
        g = mace_symmetry.sign_group(c, p)
        self.assertEqual(g.order, 8)
        self.assertEqual(len(g.rep), 66)
        self.assertTrue(np.any(g.pi[:, 0]))
        self.assertFalse(g.b[:, 0].any())
        s = mace_symmetry.Layout(c, p, g, directions=False)
        self.assertEqual(len(s.rep), 131)
        work = mace_symmetry.work(p, s)
        self.assertEqual(work["saved_edges"], 131)
        self.assertGreater(work["saved_pairs"], 0)
        # Even one representable step destroys the longitudinal reflection.
        a.positions[2, 0] = np.nextafter(a.positions[2, 0], np.inf)
        g = mace_symmetry.sign_group(Crystal.from_ase(a), p)
        self.assertEqual((g.order, len(g.rep)), (4, len(c)))

    def test_period_requires_the_same_evaluated_vectors(self):
        from ase import Atoms

        from mosaic import Crystal
        from mosaic._accelerate import Unsupported
        from mosaic._accelerate.cover import check_cover
        from mosaic._support import Support, periodic_graph

        def support(c):
            return Support(len(c), *periodic_graph(c.to_ase(), 6.0)[:3], 2), None

        for z in (2.0**-49, 2.0**-51):
            # An exact four-angstrom translation in an eight-angstrom
            # cell. A wrapped image can lose one bit in the subtraction.
            a = Atoms(
                "Si2C2",
                positions=[
                    [-2.5, 0, 0],
                    [1.5, 0, 0],
                    [2.625 + z, 2.5, 0],
                    [-1.375 + z, 2.5, 0],
                ],
                cell=[8, 5.25, 5.125],
                pbc=True,
            )
            c = Crystal.from_ase(a)
            p = support(c)[0]
            self.assertEqual(check_cover(c, p, support)[0].m, 2)
            if z == 2.0**-49:
                self.assertEqual(check_cover(c, p, support, work_bytes=512 << 20)[0].m, 2)
            else:
                with self.assertRaisesRegex(Unsupported, "translated receiver"):
                    check_cover(c, p, support, work_bytes=512 << 20)

    def test_exact_cartesian_subgroup(self):
        from ase import Atoms

        from mosaic import Crystal
        from mosaic._accelerate import mace_symmetry
        from mosaic._support import Support, periodic_graph

        for z, remaining in ((2.0**-51, 4), (2.0**-49, 8)):
            a = Atoms(
                "Si2C2",
                positions=[
                    [-2.5, 0, 0],
                    [2.5, 0, 0],
                    [2.625 + z, 2.5, 0],
                    [1.375 - z, 2.5, 0],
                ],
                cell=[4, 5, 5.125],
                pbc=True,
            )
            c = Crystal.from_ase(a)
            p = Support(len(c), *periodic_graph(a, 6.0)[:3], 2)
            g = mace_symmetry.sign_group(c, p)
            self.assertEqual(g.order, 8)
            for directions in (True, False):
                s = mace_symmetry.Layout(c, p, g, directions=directions)
                self.assertEqual(s.g.order, remaining)
                self.assertEqual(len(s.g.rep), 16 // remaining)
                r = c.positions[p.src] - c.positions[p.dst] - p.S @ c.cell
                np.testing.assert_array_equal(s.vectors.numpy(), r[s.rep])
                np.testing.assert_array_equal(r[s.g.edge_permutations(p)], r * s.q.numpy()[:, None])

    def test_packet_sizes_follow_width_and_slack(self):
        from mosaic._accelerate import Unsupported
        from mosaic.gpu import _split

        n = 215
        for w in (13, 27, 95):
            p = SimpleNamespace(
                n=n, degree=4, src=np.tile(np.arange(n), 4), counts=[None, [5] * n, [w] * n]
            )
            batch, packet, cost = _split.panels(p, w, 2**30)
            self.assertLessEqual(batch * w * 3 * 5120 * 8, _split._PANEL_BYTES)
            self.assertLessEqual(packet * w * 3 * 5120 * 8, 2 * _split._PANEL_BYTES)
            self.assertEqual(packet % batch, 0)
            self.assertLess(packet, n)
            self.assertLess(cost, 2**30)
            small, partial, used = _split.panels(p, w, cost // 2)
            self.assertLess(small, batch)
            self.assertLessEqual(small, partial)
            self.assertLessEqual(used, cost // 2)
            self.assertLess(_split.panels(p, 1, 2**30)[2], cost)
            narrow, span, charge = _split.panels(p, w, 2**30, message_width=640, history_width=80)
            self.assertGreater(narrow, batch)
            self.assertLessEqual(charge, 2**30)
            self.assertLessEqual(24 * 640 * span * w, 2 * _split._PANEL_BYTES)
            with self.assertRaises(Unsupported):
                _split.panels(p, 1, 1)

    @unittest.skipUnless(importlib.util.find_spec("e3nn"), "requires e3nn")
    def test_density_cuda_dimensions(self):
        import torch
        from e3nn import o3

        from mosaic.gpu._density import Density, dimensions
        from mosaic.gpu._split import panels

        def forecast(channels, ell=3):
            # Only shape descriptors. No acceleration qualification in this test.
            def basis(maximum):
                return o3.Irreps(
                    [(channels, (order, (-1) ** order)) for order in range(maximum + 1)]
                )

            q = basis(ell)
            d = (ell + 1) ** 2
            layers, products = [], []
            for k in range(2):
                skip = SimpleNamespace(
                    irreps_out=q if k == 0 else basis(0),
                    instructions=[(0, 0, 0, "uvw", True, 1, (channels, 3, channels))],
                )
                tp = SimpleNamespace(
                    irreps_out=SimpleNamespace(dim=(16, 40)[k] * channels),
                    irreps_in1=basis(k),
                    irreps_in2=SimpleNamespace(dim=d),
                    weight_numel=(4, 10)[k] * channels,
                )
                layers.append(
                    SimpleNamespace(
                        linear_up=SimpleNamespace(irreps_out=basis(k)),
                        linear=SimpleNamespace(irreps_out=q),
                        conv_tp=tp,
                        skip_tp=skip,
                    )
                )
                product = SimpleNamespace(irreps_in=basis(1 - k), irreps_out=basis(1 - k))
                op = SimpleNamespace(
                    correlation=3, U_tensors=lambda order: torch.empty(d**order, 16)
                )
                ops = SimpleNamespace(children=lambda op=op: iter([op]))
                products.append(
                    SimpleNamespace(
                        linear=product, symmetric_contractions=SimpleNamespace(contractions=ops)
                    )
                )
            return dimensions(SimpleNamespace(interactions=layers, products=products))

        self.assertEqual(forecast(128), Density())
        self.assertEqual(forecast(16), Density())
        dense = forecast(192)
        self.assertGreater(dense.site_bytes, Density.site_bytes)
        self.assertGreater(dense.edge_bytes, Density.edge_bytes)
        self.assertGreater(forecast(192, 4).site_bytes, dense.site_bytes)
        n, w = 100, 12
        p = SimpleNamespace(
            n=n,
            degree=4,
            counts=[None, [5] * n, [w] * n],
            total=[n, 5 * n, w * n],
            src=np.arange(4 * n) % n,
        )
        ordinary = Density().estimate(p, SimpleNamespace(tile=3))
        actual = dense.estimate(p, SimpleNamespace(tile=3))
        self.assertTrue(all(x > y for x, y in zip(actual[:-1], ordinary[:-1], strict=True)))
        self.assertEqual(actual[-1], ordinary[-1])
        # More coefficients and a larger row matrix reduce the site packet.
        self.assertLess(panels(p, 3, 1 << 27, density=dense)[0], panels(p, 3, 1 << 27)[0])

    def test_monomial_output_boundary(self):
        import torch

        from mosaic._accelerate import cpu
        from mosaic._accelerate.mace_joint import Polynomial

        if cpu.library() is None:
            self.skipTest("requires optional CPU contractions")
        n = 86  # 3 * n exceeds the 256 output rows in a C call.
        u = {}
        weights = []
        for d in (1, 2, 3):
            t = torch.zeros((3, *(16,) * d, 1), dtype=torch.float64)
            for i in range(3):
                t[i, *((2 * i,) * d), 0] = 1.0
            u[d] = t
            weights.append(torch.arange(1, 4, dtype=t.dtype)[:, None, None].expand(3, 1, 128) * d)
        op = SimpleNamespace(weights=weights[1::-1], weights_max=weights[-1], U_tensors=u.get)
        x = torch.full((n, 128, 16), 0.5, dtype=t.dtype)
        attrs = torch.eye(3, dtype=t.dtype)[torch.arange(n) % 3]
        with patch.object(cpu, "monomials", wraps=cpu.monomials) as run:
            values, jac, half = Polynomial(op).coefficients(x, attrs)
        self.assertEqual(run.call_count, 2)
        # F(x) = k*(x + 2*x^2 + 3*x^3), same action in each multiplicity.
        k = (1 + torch.arange(n) % 3).repeat_interleave(128).double()
        torch.testing.assert_close(values[:, 1, 0], k * 1.375)
        torch.testing.assert_close(jac[:, 1, 2], k * 5.25)
        torch.testing.assert_close(half[:, 18, 2], k * 6.5)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_MACE") == "1", "requires MACE-OMAT")
class CPUWork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mosaic
        from mosaic._accelerate import cpu

        if cpu.library() is None:
            raise unittest.SkipTest("requires the CPU library")
        cls.net = mosaic.load_backend("mace", device="cpu")

    def test_four_neighbours_against_native_images(self):
        from ase import Atoms

        import mosaic

        # A three-site ring in y with periodic self images on the x axis.
        # In four hops at most nine successive y indices can be reached.
        a = Atoms(
            "CuZnNi",
            positions=[[0, 0, 0], [0.1, 5.03, 0], [-0.02, 10.06, 0.05]],
            cell=[4.125, 15.09, 17],
            pbc=True,
        )
        info = mosaic.plan(a, self.net)
        self.assertEqual(info["edge_derivatives"], "cpu")
        self.assertEqual(info["edges"], 4 * len(a))
        fc = mosaic.calculate(a, self.net)
        self.assertGreater(len(fc.R), 1)
        ref = mosaic.validate(fc, self.net, method="direct", repeats=(9, 3, 1))
        self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1.0e-8)

    def test_split_across_edge_tiles_and_mixed_terms(self):
        import mosaic
        from mosaic._accelerate import cpu, mace_edges
        from tests._compare import check
        from tests.test_cuda_split import strip

        a = strip(11)
        native = mosaic.calculate(a, mosaic.load_backend("mace", acceleration="off"))
        with (
            patch.object(mace_edges, "_EDGE_TILE", 7),
            patch.object(mace_edges, "_SENDER_ROWS", 10),
            patch.object(cpu, "split", wraps=cpu.split) as run,
            patch.object(cpu, "links", wraps=cpu.links) as push,
        ):
            fc = mosaic.calculate(a, self.net)
        edges = fc.metadata["plan"]["edges"]
        self.assertEqual(run.call_count, 2 * ((edges + 6) // 7))
        self.assertGreater(push.call_count, len(a))
        self.assertTrue(all(len(c.args[1]) <= 10 for c in push.call_args_list))
        self.assertEqual(fc.metadata["site_transport"], "incoming-links")
        self.assertNotIn("sender_table_rows", fc.metadata)
        self.assertEqual(fc.metadata["site_polynomial"], "monomials")
        check(native, fc, mask=False, extended=True)
        with (
            patch.object(mace_edges, "_EDGE_TILE", 3),
            patch.object(mace_edges, "_stream", return_value=True),
            patch.object(cpu, "split", wraps=cpu.split) as packets,
        ):
            streamed = mosaic.calculate(a, self.net)
        self.assertEqual(streamed.metadata["bond_packet_edges"], [3, 3])
        self.assertEqual(sum(len(c.args[1]) for c in packets.call_args_list), 2 * edges)
        self.assertTrue(all(len(c.args[1]) <= 3 for c in packets.call_args_list))
        check(native, streamed, mask=False, extended=True)

    def test_signed_representatives_and_proof_rejection(self):
        from ase import Atoms

        import mosaic
        from mosaic._accelerate import Unsupported, mace_edges, mace_symmetry
        from tests._compare import check

        a = Atoms(
            "TiO6",
            positions=np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]) * [2.25, 2.375, 2.5],
            cell=[7.5, 7.75, 8.375],
            pbc=True,
        )
        fc = mosaic.calculate(a, self.net)
        self.assertEqual(fc.metadata["representative_derivatives"], "angular-radial")
        self.assertLess(fc.metadata["orbit_sites"], len(a))
        self.assertGreater(fc.metadata["signed_work"]["saved_pairs"], 0)
        with (
            patch.object(mace_symmetry, "covariance", side_effect=Unsupported("proof")),
            patch.object(mace_edges, "_EDGE_TILE", 6),
        ):
            full = mosaic.calculate(a, self.net)
            with patch.object(mace_edges, "_reuse", return_value=False):
                separate = mosaic.calculate(a, self.net)
            with patch.object(mace_edges, "_stream", return_value=True):
                pooled = mosaic.calculate(a, self.net)
        self.assertNotIn("symmetry_method", full.metadata)
        self.assertIn("edge_derivatives", full.metadata)
        self.assertEqual(full.metadata["sender_table_rows"], full.metadata["plan"]["reached"][1])
        self.assertNotIn("sender_table_rows", separate.metadata)
        self.assertIn("bond_packet_edges", pooled.metadata)
        self.assertIn("sender_table_rows", pooled.metadata)
        check(pooled, full, mask=False, extended=True)
        check(separate, full, mask=False, extended=True)
        check(full, fc, mask=False, extended=True)


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_CUDA") == os.getenv("MOSAIC_TEST_MACE") == "1",
    "requires CUDA MACE",
)
class TiledCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mosaic

        cls.net = mosaic.load_backend("mace", device="cuda:0", tile=3)

    def test_partial_packets_and_gram_slabs(self):
        import mosaic
        from mosaic.gpu import _signed, _split
        from tests._compare import check
        from tests.test_cuda_split import strip

        a = strip(17)
        ref = mosaic.calculate(a, mosaic.load_backend("mace", device="cuda:0", acceleration="cuda"))
        with (
            patch.object(_signed, "choose", return_value=None),
            patch.object(_split, "_PANEL_BYTES", 24 * 5120 * 31),
            patch.object(_split, "choose", lambda *args: _split.prepare(*args, group=True)),
        ):
            result = mosaic.calculate(a, self.net)
        self.assertEqual(result.metadata["site_batch"], 2)
        self.assertEqual(result.metadata["site_panel_rows"], 4 * 13)
        check(ref, result, mask=False, extended=True)

    def test_tiled_signed_gather_with_permuted_sites(self):
        import torch

        import mosaic
        from mosaic._accelerate import mace_symmetry
        from mosaic.gpu import _signed

        c = mosaic.Crystal.from_ase(ring(11))
        p = self.net._support(c)[0]
        plan = _signed.prepare(self.net, c, p, 2**30, {"admission_bytes": 0}, mace_symmetry.SIGNED)
        g = plan.layout.g
        grid = torch.zeros(p.length, 9, device=self.net.device, dtype=torch.float64)
        for site in range(p.n):
            left, right = p.pairs(2, site)
            grid[left[0] + right[-1]] = site + torch.arange(9, device=grid.device)
        expected = grid.cpu()
        g.average_direct(p, expected)
        with patch.object(_signed, "_BLOCKS", 3 * g.order * p.n):
            result = plan.average(grid)
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    def test_insufficient_map_or_panel_workspace(self):
        import mosaic
        from mosaic.gpu import _scatter, _split
        from tests._compare import check
        from tests.test_cuda_split import strip

        a = strip(17)
        fc = mosaic.calculate(a, self.net)
        self.assertIn("receiver_index", fc.metadata)
        with patch.object(_scatter, "_HOST", 1):
            local = mosaic.calculate(a, self.net)
        self.assertNotIn("receiver_index", local.metadata)
        self.assertGreater(local.metadata["site_batch"], 1)
        check(local, fc, mask=False, extended=True)
        p = self.net._support(mosaic.Crystal.from_ase(a))[0]
        info = {"schedule": {"tile": 3}, "admission_bytes": 1}
        cost = 1 + _split.edge_workspace(len(p.src))
        self.assertIsNone(_split.choose(self.net, p, cost - 1, info))
        self.assertEqual(info["admission_bytes"], 1)
        plan = _split.choose(self.net, p, cost, info)
        self.assertFalse(plan.batch)
        self.assertEqual(info["admission_bytes"], cost)


if __name__ == "__main__":
    unittest.main()
