"""Transport addresses and actions without relying on a particular checkpoint."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tests.test_receiver_work import neighborhood


def wrapped(n, depth):
    from mosaic._support import Support

    base = neighborhood(n)
    cells = np.random.default_rng(3517).integers(-1, 2, (n, 3))
    shifts = base.S + cells[base.src] - cells[base.dst]
    return Support(n, base.src, base.dst, shifts, depth)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ReceiverTables(unittest.TestCase):
    def test_all_depths_and_multiplicities(self):
        import torch

        from mosaic._accelerate.receivers import Index
        from mosaic._edge import _local, _pairs
        from mosaic.gpu import _scatter
        from mosaic.gpu._images import Images

        for n, depth in ((8, 2), (9, 3), (41, 5)):
            p = wrapped(n, depth)
            for dense in (False, True):
                with (
                    self.subTest(n=n, depth=depth, dense=dense),
                    patch.object(_scatter, "_dense", return_value=dense),
                    patch.object(_scatter, "_LINK_TILE", 13),
                ):
                    index = Index(p, use_dense=dense, tile=13)
                    maps = _scatter.tables(p, "cpu")
                    for k in range(1, depth + 1):
                        width, direct, order, pairs = index.cpu(k)
                        w, col, ids = _local(p, k, "cpu")
                        self.assertEqual(width, w)
                        checks = (direct, col), (order, ids), (pairs, _pairs(p, k, w, "cpu"))
                        for x, ref in checks:
                            self.assertEqual(x.dtype, np.int64)
                            np.testing.assert_array_equal(x, ref.numpy())
                        actual = maps[k - 1]
                        expected = Images(p, k, "cpu", padded=True)
                        for key in ("center", "direct", "pairs"):
                            x, ref = getattr(actual, key), getattr(expected, key)
                            self.assertTrue(torch.equal(x, ref))
                        if k == 1:
                            self.assertIsNone(actual.links)
                            continue
                        self.assertTrue(torch.equal(expected.ends, actual.ends))
                        self.assertTrue(torch.equal(expected.links.ids, actual.links.ids))
                        self.assertTrue(torch.equal(expected.links.ptr, actual.links.ptr))
                        self.assertGreater(actual.links.ptr.diff().max().item(), 1)
                        # Check each real CPU incidence against the same
                        # destination in stable CSR. Padding contributes none.
                        edges, sources, destinations = actual.links.ids.numpy().T
                        np.testing.assert_array_equal(
                            order[p.n + edges, sources % order.shape[1]], destinations
                        )

    def test_corrupt_prefix_and_wrong_center(self):
        from mosaic._accelerate.receivers import Index

        p = wrapped(8, 4)
        p.orders[2][0][1:3] = p.orders[2][0][1:3][::-1]
        with self.assertRaisesRegex(ValueError, "non-nested"):
            Index(p)
        p.orders[-1][0][0] = 1
        with self.assertRaisesRegex(ValueError, "receiver center"):
            Index(p)

    def test_workspace_and_operation_preflight(self):
        from mosaic._accelerate import Unsupported, receivers
        from mosaic.gpu import _scatter
        from mosaic.gpu._affine import Layer
        from mosaic.gpu._angular import AngularPlan

        p = wrapped(12, 4)
        ops = [Layer.__new__(Layer) for _ in range(p.depth)]
        for op in ops:
            op.angular = AngularPlan.__new__(AngularPlan)
            op.angular.scalar = False
            op.angular.work = np.ones((1, 8), np.int32)
        b = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        schedule = SimpleNamespace(angular_rows=1)
        links, host, extra = _scatter.workspace(p)
        self.assertEqual(links, sum(p.counts[-2][src] for src in p.src))
        self.assertGreater(receivers.host_bytes(p, cpu=True), host)
        with self.assertRaisesRegex(Unsupported, "workspace"):
            receivers.host_bytes(p, cpu=True, limit=128)
        params = b, p, ops, schedule
        costs = {"admission_bytes": 7, "host_table_bytes": 9, "host_limit_bytes": 9 + host}
        self.assertIs(_scatter.prepare(*params, 7 + extra, costs.copy()), _scatter.tables)
        for budget, limit in ((6 + extra, 9 + host), (7 + extra, 8 + host)):
            info = dict(costs, host_limit_bytes=limit)
            with self.assertRaisesRegex(Unsupported, "workspace"):
                _scatter.prepare(*params, budget, info)
            self.assertEqual(info["admission_bytes"], 7)
            self.assertNotIn("fused_scatter", info)
        ops[-2].angular.work = []
        with self.assertRaisesRegex(Unsupported, "angular"):
            _scatter.prepare(*params, 7 + extra, costs.copy())
        # A same-shaped object unverified as an affine layer must fail
        # even if it advertises the old backend and endpoint identity.
        b.name = "nequip"
        ops[-2] = SimpleNamespace(nequip=True, angular=ops[-1].angular)
        with self.assertRaisesRegex(Unsupported, "affine"):
            _scatter.prepare(*params, 7 + extra, costs.copy())


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_CUDA") == "1" and importlib.util.find_spec("e3nn"),
    "requires CUDA and e3nn",
)
class ReceiverAction(unittest.TestCase):
    def test_receiver_division_preference(self):
        from e3nn import o3

        from mosaic.gpu._angular import AngularPlan
        from mosaic.gpu._build import _prefer_receiver_maps

        def prefer(s, v, count=64, depth=2, reverse=False):
            paths = [(0, 0, 0, "uvu", True), (1, 1, 1, "uvu", True)]
            tp = o3.TensorProduct(
                f"{s}x0e + {v}x1o",
                "1x0e + 1x1o",
                f"{s}x0e + {v}x0e",
                paths[::-1] if reverse else paths,
                internal_weights=False,
                shared_weights=False,
            )
            endpoint = SimpleNamespace(denominator=2.0)
            op = SimpleNamespace(endpoint=endpoint, angular=AngularPlan(tp))
            p = SimpleNamespace(depth=depth, total=[1, count])
            return _prefer_receiver_maps(p, [op] * depth)

        self.assertTrue(prefer(16, 16))
        self.assertTrue(prefer(128, 64))
        self.assertFalse(prefer(16, 16, count=63))
        self.assertFalse(prefer(16, 16, depth=5))
        self.assertFalse(prefer(16, 16, reverse=True))
        self.assertFalse(prefer(15, 16))
        self.assertFalse(prefer(129, 64))

    def test_instruction_offsets_and_one_row_tiles(self):
        import torch
        from e3nn import o3

        from mosaic._trained import default_dtype
        from mosaic.gpu import _scatter
        from mosaic.gpu._angular import AngularPlan
        from mosaic.gpu._images import Images

        p = wrapped(7, 3)
        dev = torch.device("cuda", 0)
        rng = torch.Generator(device=dev).manual_seed(3555)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64, device=dev)

        paths = [(0, 0, 0, "uvu", True), (1, 1, 1, "uvu", True)]
        maps = _scatter.tables(p, dev)
        with default_dtype(torch.float64), torch.no_grad():
            for s, v, reverse in ((128, 64, False), (128, 64, True), (4, 2, True)):
                tp = o3.TensorProduct(
                    f"{s}x0e + {v}x1o",
                    "1x0e + 1x1o",
                    f"{s}x0e + {v}x0e",
                    paths[::-1] if reverse else paths,
                    internal_weights=False,
                    shared_weights=False,
                ).to(dev)
                angular = AngularPlan(tp)
                self.assertEqual(angular.scalar, (s, v, reverse) == (128, 64, False))
                y = rand(len(p.src), 4)
                weights = rand(len(p.src), s + v)
                bound = angular.bind(y, weights)
                for k in (2, 3):
                    links = maps[k - 1].links
                    x = rand(links.inputs, 3, angular.fin)
                    expected = rand(links.count, 3, angular.fout)
                    got = expected.clone()
                    ref = Images(p, k, dev, padded=True).links
                    edge, src, dst = ref.ids.long().T
                    expected.index_add_(0, dst, tp(x[src], y[edge, None], weights[edge, None]))
                    for lo in range(len(got)):
                        bound.add(x, links, got[lo : lo + 1], first=lo)
                    torch.testing.assert_close(got, expected, atol=2e-11, rtol=2e-11)


@unittest.skipUnless(importlib.util.find_spec("sevenn"), "requires SevenNet")
class ActiveInputs(unittest.TestCase):
    def test_linear_skip_and_same_width_counterexamples(self):
        import torch

        import mosaic
        from mosaic._accelerate import nequip_cpu, reuse
        from mosaic._trained import default_dtype
        from tests._models import _sevennet

        def model(skip, bias):
            net, _, _ = _sevennet(skip=skip, bias=bias)
            backend = mosaic.load_backend("sevennet", model=net.double(), device="cpu")
            return backend._message_steps()

        with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
            torch.random.default_generator.manual_seed(3501)
            steps = model("linear", False)
            p = neighborhood(121)
            self.assertEqual(nequip_cpu._scalar_channels(steps), (4, 4))
            self.assertTrue(nequip_cpu.narrow(steps, p, 16))
            self.assertFalse(nequip_cpu.eligible(steps, p))
            for skip, bias in (("linear", True), ("nequip", False)):
                incompatible = model(skip, bias)
                self.assertIsNone(nequip_cpu._scalar_channels(incompatible))
            tp = steps[1].block[3].convolution
            with patch.object(tp, "instructions", tp.instructions[::-1]):
                self.assertIsNone(nequip_cpu._scalar_channels(steps))
            with patch.object(tp, "shared_weights", True):
                self.assertIsNone(nequip_cpu._scalar_channels(steps))
            types = torch.tensor([0, 1, 1])
            src, dst = torch.tensor([[1, 1, 0, 2, 2], [0, 2, 1, 0, 1]])
            r = torch.randn(len(src), 3).requires_grad_()
            active = nequip_cpu.endpoints(steps, types, src, dst, r)
            full = reuse._full_pre(steps, types, src, dst, r)
            for step in steps:
                h = torch.randn(len(types) + len(src), step.block[2].linear.irreps_in.dim)
                h.requires_grad_()
                a = active(step, h)[0]
                b = full(step, h)[0]
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
                probe = torch.randn_like(a)
                for arg in (h, r):
                    x, y = (
                        torch.autograd.grad(out, arg, probe, retain_graph=True)[0] for out in (a, b)
                    )
                    torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
