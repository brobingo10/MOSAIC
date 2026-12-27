"""Optional real-device budget and full-object integration check."""

import os
import unittest
from unittest.mock import patch

import mosaic


@unittest.skipUnless(
    os.environ.get("MODEL_MODE") == "nequip"
    and os.environ.get("NEQUIP_SIZE") == "M"
    and os.environ.get("CUDA_VISIBLE_DEVICES"),
    "requires a selected NequIP-M CUDA device",
)
class CudaPolicy(unittest.TestCase):
    def test_forecast_limits_tiling_and_fallback(self):
        import numpy as np
        from ase.build import bulk

        from mosaic.gpu import Unavailable, forecast
        from tests._compare import check

        c = bulk("Si", "diamond", a=5.54, cubic=True)
        c.positions += np.random.default_rng(404801).normal(0, 0.006, (8, 3))

        def net(**options):
            return mosaic.load_backend("nequip", engine="auto", device="cuda:0", **options)

        fast = net()
        sizes = forecast(c, fast)
        full = sizes["preferred"]["admission_bytes"]
        low = sizes["minimum"]["admission_bytes"]
        self.assertLess(low, full)
        plan = mosaic.plan(c, fast)
        self.assertEqual(plan["engine"], "gpu-nequip")
        old = mosaic.calculate(c, net(acceleration="off"))
        with self.assertRaises(MemoryError):
            mosaic.plan(c, net(workspace_bytes=low - 1))
        with self.assertRaises(MemoryError):
            mosaic.plan(c, net(host_table_limit=sizes["preferred"]["host_table_bytes"] - 1))
        limit = (low + full) // 2
        small = net(workspace_bytes=limit)
        tile = mosaic.plan(c, small)
        self.assertLessEqual(tile["admission_bytes"], limit)
        self.assertNotEqual(plan["schedule"], tile["schedule"])
        check(old, mosaic.calculate(c, small), extended=True)
        with patch("mosaic.gpu._build.module", side_effect=Unavailable("compiler")):
            self.assertIn("compiler", mosaic.plan(c, fast)["acceleration_fallback"])
            with self.assertRaises(MemoryError):
                mosaic.plan(c, small)
        with (
            patch("mosaic.gpu._build.Planner.execute", side_effect=ArithmeticError("late")),
            patch.object(fast, "_baseline_build") as retry,
        ):
            with self.assertRaisesRegex(ArithmeticError, "late"):
                mosaic.calculate(c, fast)
            retry.assert_not_called()
