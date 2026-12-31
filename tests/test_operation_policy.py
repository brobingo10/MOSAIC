"""Selection of shared operations after native interpretation and before AD."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torch"), "requires torch")
class Contracts(unittest.TestCase):
    def test_native_boundary(self):
        from mosaic._accelerate import Unsupported, eligibility, endpoints
        from mosaic._registry import ADAPTERS

        self.assertEqual(eligibility.PROGRAMS.keys(), eligibility.QUALIFIED.keys())
        self.assertEqual(set(ADAPTERS) - eligibility.PROGRAMS.keys(), {"graph", "tece", "prophet"})
        self.assertIs(eligibility.PROGRAMS["sevennet"], eligibility.PROGRAMS["nequip"])
        # A duck-typed step does not establish the native operation. Neither
        # a checkpoint nor a caller may declare its own interpretation.
        for field in ("sender", "conv", "block"):
            step = SimpleNamespace(**{field: object()})
            with self.assertRaises(Unsupported):
                eligibility.packed_layout([None, step])
            with self.assertRaises(Unsupported):
                endpoints.angular(step)
        for name in ADAPTERS:
            with self.assertRaisesRegex(Unsupported, "unreviewed"):
                eligibility.check(SimpleNamespace(name=name, affine=True, center_first=True))

    def test_shared_geometry_requires_same_features(self):
        from dataclasses import replace

        from mosaic._accelerate import Unsupported
        from mosaic._accelerate.endpoints import AngularEndpoint, shared_basis

        a = AngularEndpoint(None, None, None, None, None, False, (object(),), "A", "W")
        shared_basis([a, replace(a, radial=object())])
        for change in ({"basis": (object(),)}, {"angular_key": "W"}, {"embed": object()}):
            with self.assertRaisesRegex(Unsupported, "basis"):
                shared_basis([a, replace(a, **change)])

    def test_cold_angular_workspace_survives_tile_reduction(self):
        from mosaic.gpu import _plan

        p = SimpleNamespace(n=2, length=4, size=1, counts=[[1, 1], [2, 2]], src=[0, 1])
        for name in ("nequip", "sevennet"):
            b = SimpleNamespace(name=name, tile=2)
            with patch.object(_plan, "_affine", return_value=(1 << 20, 0, 0, 0, 0)):
                minimum = int(1.20 * (1 << 20)) + (28 << 20)
                _, plan = _plan.select(p, b, [], minimum)
                self.assertEqual(plan["cold_workspace_bytes"], 20 << 20)
                self.assertEqual(plan["admission_bytes"], minimum)
                with self.assertRaisesRegex(MemoryError, "no admitted schedule"):
                    _plan.select(p, b, [], minimum - 1)


@unittest.skipUnless(
    all(find_spec(p) for p in ("torch", "ase", "matscipy", "torch_geometric")),
    "requires the SchNet environment",
)
class ScalarReceivers(unittest.TestCase):
    def test_index_is_independent_of_angular_action(self):
        from ase import Atoms

        import mosaic
        from mosaic._accelerate import policy, receivers
        from tests.test_dispatch import Policy

        Policy.setUpClass()
        net = Policy().net()
        a = Atoms(
            "SiCSiCSi",
            positions=[[2.5 * i, i % 2, 0.0] for i in range(5)],
            cell=[12.5, 20.0, 20.0],
            pbc=True,
        )
        a.positions[1, 0] -= 12.5
        with patch.object(policy, "_prefer_receiver_maps", return_value=True):
            p, _ = net._support(mosaic.Crystal.from_ase(a))
            cap = policy._work(p, 32) + receivers.host_bytes(p, cpu=True)
            with patch.object(policy, "_CPU_WORK", cap - 1):
                small = mosaic.plan(a, net)
                self.assertNotIn("receiver_index", small)
                self.assertIn("workspace", small["receiver_reason"])
                fallback = mosaic.calculate(a, net)
            with patch.object(policy, "_CPU_WORK", cap):
                plan = mosaic.plan(a, net)
                fc = mosaic.calculate(a, net)
            self.assertEqual(plan["receiver_index"], fc.metadata["receiver_index"])
            self.assertNotIn("active_endpoints", plan)
            np.testing.assert_array_equal(fc.R, fallback.R)
            np.testing.assert_allclose(fc.B, fallback.B, rtol=0, atol=1e-11)
            report = mosaic.validate(fc, net, method="direct")
            self.assertTrue(report["passed"])
            self.assertLess(report["max_abs"]["image_blocks_eV_A2"], 1e-8)
            with (
                patch.object(receivers.Index, "cpu", side_effect=ValueError("lost incidence")),
                patch.object(net, "_baseline_build") as retry,
                self.assertRaisesRegex(ValueError, "lost incidence"),
            ):
                mosaic.calculate(a, net)
            retry.assert_not_called()
