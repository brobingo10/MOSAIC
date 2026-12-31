"""Receiver maps can be checked on the host, without a GPU or checkpoint."""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def neighborhood(n, span=1):
    """Uneven rings, self images, and many paths to the same destination."""
    from mosaic._support import Support

    edges = []
    for i in range(n):
        for delta in range(1, 1 + (2 if i % 3 else 1)):
            j = (i + delta) % n
            t = span if i + delta >= n else 0
            edges.extend([(i, j, t, 0, 0), (j, i, -t, 0, 0)])
        if i % 4 == 0:
            edges.extend([(i, i, 0, 1, 0), (i, i, 0, -1, 0)])
    table = np.asarray(edges, dtype=np.int32)
    np.random.default_rng(125).shuffle(table)
    return Support(n, table[:, 0], table[:, 1], table[:, 2:], 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class ReceiverWork(unittest.TestCase):
    def test_narrow_endpoint_work_and_thread_controls(self):
        from mosaic._accelerate import nequip_cpu

        with (
            patch.object(nequip_cpu, "_scalar_channels", return_value=(29, 17)),
            patch("torch.get_num_threads", return_value=1),
        ):
            p = neighborhood(57)
            self.assertTrue(nequip_cpu.narrow(None, p, 80))
            self.assertFalse(nequip_cpu.narrow(None, p, 79))
            self.assertFalse(nequip_cpu.narrow(None, neighborhood(6), 80))
            self.assertFalse(nequip_cpu.eligible(None, p))
            with patch("torch.get_num_threads", return_value=2):
                self.assertTrue(nequip_cpu.narrow(None, p, 80))

    def test_fused_admission_charges_the_grid_and_live_packets(self):
        from mosaic._accelerate import nequip_cpu, policy

        def layer(u, v):
            linear = SimpleNamespace(
                irreps_in=SimpleNamespace(dim=u), irreps_out=SimpleNamespace(dim=v)
            )
            return SimpleNamespace(down=linear, residual=False)

        steps = [layer(128, 384), layer(192, 128)]
        p = SimpleNamespace(
            n=64,
            degree=42,
            src=np.repeat(np.arange(64), 42),
            counts=[None, [43] * 64, [249] * 64],
            length=307200,
        )
        sites = nequip_cpu.packet(p, 128)
        self.assertTrue(0 < sites < p.n)
        self.assertLessEqual(24 * sites * 249 * 320, nequip_cpu._PACKET_BYTES)
        with patch.object(nequip_cpu, "angular", lambda step: step):
            self.assertLessEqual(nequip_cpu.work(steps, p), policy._CPU_WORK)
            p.length *= 12
            self.assertGreater(nequip_cpu.work(steps, p), policy._CPU_WORK)
        # Even a single receiver can violate the C packet's incidence limit.
        p.degree = 1024
        p.counts = [None, [1025] * 64, [1025] * 64]
        self.assertEqual(nequip_cpu.packet(p, 128), 0)

    def test_serial_packets_on_shuffled_ragged_edges(self):
        import torch

        from mosaic._accelerate import cpu, nequip_cpu
        from mosaic._edge import _local

        if cpu.library() is None:
            self.skipTest("requires the optional CPU library")
        p = neighborhood(13)
        w = max(p.counts[1])
        v, _, dest = _local(p, 2, "cpu")
        source = torch.as_tensor(p.src, dtype=torch.long)
        g = torch.Generator().manual_seed(3804)

        def normal(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.float64)

        e = len(source)
        x = normal(p.n, 3 * w, 320)
        for i, m in enumerate(p.counts[1]):
            x[i, 3 * m :] = 0.0
        kernel = SimpleNamespace(kernels=(normal(e, 1, 1), normal(e, 3, 1)), weights=normal(e, 192))
        matrix = normal(192, 19)
        dz = normal(p.n * v, 3, 19)
        # Use the unmodified scatter ABI on the full destination range as oracle.
        wide = nequip_cpu.accumulate(kernel, x, source, dest[p.n :], len(dz))
        reference = dz + wide @ matrix
        # Force a short final tile. Rows map to several of the same targets.
        bound = 4 * v * 24 * (192 + matrix.size(1))
        with (
            patch.object(nequip_cpu, "_PACKET_BYTES", bound),
            patch.object(cpu, "scatter", wraps=cpu.scatter) as scatter,
        ):
            nequip_cpu.transport(kernel, lambda u: u @ matrix, p, x, source, dest[p.n :], dz)
        self.assertEqual([a.args[-1] for a in scatter.call_args_list], [4 * v] * 3 + [v])
        torch.testing.assert_close(dz, reference, atol=1e-11, rtol=1e-13)

    def test_fusion_prices_physical_links(self):
        from mosaic._accelerate import nequip_cpu
        from mosaic._support import Support

        p = neighborhood(13)
        self.assertTrue(nequip_cpu.prefer(p))
        # The same site count with two neighbors per receiver.
        i = np.arange(p.n)
        a = np.repeat(i, 2)
        b = np.column_stack(((i - 1) % p.n, (i + 1) % p.n)).ravel()
        q = Support(p.n, a, b, np.zeros((len(a), 3), np.int32), 2)
        self.assertLess(nequip_cpu._message_bytes(q), nequip_cpu._message_bytes(p))
        self.assertEqual(nequip_cpu._message_bytes(q), len(a) * 3 * 3 * 512 * 8)
        tiny = Support(2, np.array([0, 1]), np.array([1, 0]), np.zeros((2, 3)), 2)
        self.assertFalse(nequip_cpu.prefer(tiny))

    def test_both_lookups_and_partial_tiles(self):
        import torch

        from mosaic.gpu import _images, _scatter

        for n in (6, 7, 8, 9, 41):
            p = neighborhood(n)
            first, second = (_images.Images(p, k, "cpu", padded=True) for k in (1, 2))
            self.assertGreater(max(p.counts[2]), min(p.counts[2]))
            for dense in (False, True):
                with (
                    self.subTest(n=n, dense=dense),
                    patch.object(_scatter, "_dense", return_value=dense),
                    patch.object(_scatter, "_LINK_TILE", 7),
                ):
                    old, new = _scatter.tables(p, "cpu")
                    for key in ("center", "direct", "pairs"):
                        self.assertTrue(torch.equal(getattr(old, key), getattr(first, key)))
                        self.assertTrue(torch.equal(getattr(new, key), getattr(second, key)))
                    self.assertTrue(torch.equal(new.ends, second.ends))
                    self.assertTrue(torch.equal(new.links.ids, second.links.ids))
                    self.assertTrue(torch.equal(new.links.ptr, second.links.ptr))

    def test_sparse_large_address_range(self):
        from mosaic.gpu import _scatter

        p = neighborhood(41, 128)
        self.assertGreater(p.N, 65536)
        self.assertFalse(_scatter._dense(p))
        _, m = _scatter.tables(p, "cpu")
        self.assertEqual(len(m.links.ids), sum(p.counts[1][i] for i in p.src))

    def test_host_lookup_follows_incidences_and_remaining_budget(self):
        from mosaic.gpu import _scatter

        p = SimpleNamespace(
            n=40,
            N=10000,
            total=[40, 800, 4800],
            counts=[None, [20] * 40, [120] * 40],
            src=np.arange(800) % 40,
        )
        self.assertTrue(_scatter._dense(p))
        _, _, links, common = _scatter._sizes(p)
        self.assertEqual(links, 16000)
        with patch.object(_scatter, "_HOST", common + 4 * p.n * p.N - 1):
            self.assertFalse(_scatter._dense(p))
            self.assertLess(_scatter.workspace(p)[1], _scatter._HOST)
        p.src = np.arange(80) % 40
        self.assertFalse(_scatter._dense(p))

    def test_reject_signed_alias_in_both_lookups(self):
        from mosaic.gpu import _scatter

        p = neighborhood(8)
        sites = np.repeat(np.arange(p.n), p.counts[2])
        labels = np.concatenate(p.orders[2])
        width = max(p.counts[2])
        rows = sites * width + np.arange(len(labels)) - p.cuts[2][sites]
        for dense in (True, False):
            with patch.object(_scatter, "_dense", return_value=dense):
                slots = _scatter._lookup(p, width, labels, sites, rows)
                np.testing.assert_array_equal(slots(sites, labels), rows)
                # Address zero and its negative one-box alias index the
                # same cell of a dense array but only one is a valid label.
                with self.assertRaisesRegex(ValueError, "missing receiver label"):
                    slots(np.array([0]), np.array([-p.N]))

    def test_incomplete_packet_and_preflight(self):
        from mosaic._accelerate import Unsupported
        from mosaic.gpu import _scatter
        from mosaic.gpu._affine import Layer
        from mosaic.gpu._angular import AngularPlan

        p = neighborhood(22)
        net = SimpleNamespace(name="nequip", device=SimpleNamespace(type="cuda"))
        angular = AngularPlan.__new__(AngularPlan)
        angular.scalar = True
        ops = [Layer.__new__(Layer) for _ in range(2)]
        ops[1].angular = angular
        schedule = SimpleNamespace(angular_rows=53)
        self.assertLess(schedule.angular_rows, max(p.counts[2]) * p.n)
        info = {"admission_bytes": 100}
        args = net, p, ops, schedule
        # A single receiver can span several device launches.
        short = SimpleNamespace(angular_rows=1)
        self.assertIs(_scatter.choose(net, p, ops, short, 1 << 30, dict(info)), _scatter.tables)
        short.angular_rows = 0
        self.assertIsNone(_scatter.choose(net, p, ops, short, 1 << 30, dict(info)))
        for host, device in ((1, 1 << 30), (1 << 30, 101)):
            with patch.object(_scatter, "_HOST", host), self.assertRaises(Unsupported):
                _scatter.prepare(*args, device, info)
            self.assertEqual(info, {"admission_bytes": 100})
        self.assertIs(_scatter.prepare(*args, 1 << 30, info), _scatter.tables)
        self.assertEqual(info["admission_bytes"], 100 + info["receiver_workspace_bytes"])
        self.assertGreater(info["receiver_host_bytes"], 4 * p.n * p.N)
        ops[-1].angular.scalar = False
        with self.assertRaises(Unsupported):
            _scatter.prepare(*args, 1 << 30, info)
        angular.work = np.array([[0, 0, 0, 0, 1, 1, 0, 16]], dtype=np.int32)
        self.assertIs(_scatter.prepare(*args, 1 << 30, info), _scatter.tables)
        ops[0] = SimpleNamespace(nequip=True)
        with self.assertRaises(Unsupported):
            _scatter.prepare(*args, 1 << 30, info)


def periodic_alloy():
    """Nine distinct sites. Each atom has two translated copies of itself."""
    from ase import Atoms

    yz = np.indices((3, 3)).reshape(2, -1).T * 3.625
    x = np.arange(9) ** 2 / 1024
    return Atoms("Si3C2Si4", positions=np.column_stack((x, yz)), cell=[3.25, 24, 24], pbc=True)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_NEQUIP") == "1", "requires NequIP")
class PhysicalReceivers(unittest.TestCase):
    def test_cpu_beyond_eight_against_native_images(self):
        import mosaic
        from mosaic._accelerate import cpu, nequip_cpu, policy

        if cpu.library() is None:
            self.skipTest("requires the CPU library")
        net = mosaic.load_backend("nequip", device="cpu")
        a = periodic_alloy()
        with patch.object(nequip_cpu, "_PACKET_BYTES", 1):
            fc = mosaic.calculate(a, net)
        self.assertTrue(fc.metadata["fused_scatter"])
        self.assertEqual(fc.metadata["fused_packet_sites"], 1)
        self.assertLessEqual(fc.metadata["fused_work_bytes"], policy._CPU_WORK)
        self.assertGreater(len(fc.R), 1)
        ref = mosaic.validate(fc, net, method="direct", repeats=(9, 1, 1))
        self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1.0e-8)
        with patch.object(nequip_cpu, "work", return_value=policy._CPU_WORK + 1):
            self.assertNotIn("fused_scatter", mosaic.plan(a, net))

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_CUDA") == "1", "requires CUDA")
    def test_partial_cuda_messages_against_native_images(self):
        from dataclasses import asdict, replace

        import mosaic
        from mosaic.gpu import _plan

        net = mosaic.load_backend("nequip", device="cuda:0")
        select = _plan.select

        def tiled(p, backend, ops, budget):
            s, data = select(p, backend, ops, budget)
            w = max(p.counts[2])
            # A tile ends inside a receiver. The final tile is short.
            rows = w - 1
            self.assertGreater(p.n * w % rows, 0)
            s = replace(s, angular_rows=rows)
            mem = _plan.estimate(p, backend.name, ops, s)
            self.assertLessEqual(mem["admission_bytes"], budget)
            return s, dict(data, **mem) | {"schedule": asdict(s)}

        with patch.object(_plan, "select", tiled):
            fc = mosaic.calculate(periodic_alloy(), net)
        self.assertEqual(fc.metadata["fused_scatter"], "cuda-receiver-lists")
        self.assertGreater(len(fc.R), 1)
        ref = mosaic.validate(fc, net, method="direct", repeats=(9, 1, 1))
        self.assertLess(ref["max_abs"]["image_blocks_eV_A2"], 1.0e-8)


if __name__ == "__main__":
    unittest.main()
