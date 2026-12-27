"""Cross-path and preflight regressions for the integrated dispatcher."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import mosaic


class Controls(unittest.TestCase):
    def test_cli_settings(self):
        from mosaic.cli import _model_options, _parser

        args = _parser().parse_args(
            [
                "plan",
                "small.xyz",
                "--backend",
                "nequip",
                "--engine",
                "auto",
                "--acceleration",
                "cuda",
                "--workspace-bytes",
                "7000000",
                "--host-table-limit",
                "80000000",
            ]
        )
        options = _model_options(args)
        self.assertEqual(options["acceleration"], "cuda")
        self.assertEqual(options["workspace_bytes"], 7000000)
        self.assertEqual(options["host_table_limit"], 80000000)

    def test_invalid_options_before_checkpoint(self):
        for options in [
            {"acceleration": "guess"},
            {"workspace_bytes": True},
            {"workspace_bytes": -1},
            {"host_table_limit": 1.5},
            {"host_table_limit": 4, "acceleration": "off"},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                mosaic.load_backend("mace", "missing", **options)


@unittest.skipUnless(
    all(find_spec(k) for k in ("torch", "ase", "torch_geometric", "matscipy")), "needs SchNet"
)
class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from importlib.metadata import version

        if version("torch").split("+")[0] != "2.10.0" or version("torch-geometric") != "2.8.1":
            raise unittest.SkipTest("requires the qualified SchNet environment")
        from tests.geometry_cases import structure

        cls.a = structure("diamond")
        cls.big = structure("skew")
        cls.broken = structure("near")

    def net(self, mode="auto", **options):
        import torch
        from torch_geometric.nn.models import SchNet

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(87)
            model = SchNet(
                hidden_channels=32,
                num_filters=32,
                num_interactions=3,
                num_gaussians=16,
                cutoff=6.0,
                max_num_neighbors=96,
                atomref=torch.randn(100, 1),
            )
        return mosaic.load_backend(model=model, acceleration=mode, **options)

    def test_cover_then_joint_and_ulp(self):
        from mosaic._accelerate import Unsupported
        from tests._compare import check

        fast, old = self.net(), self.net("off")
        for c in (self.big, self.broken):
            ref = mosaic.calculate(c, old)
            plan = mosaic.plan(c, fast)
            fc = mosaic.calculate(c, fast)
            self.assertEqual(plan["engine"], fc.metadata["engine"])
            check(ref, fc, extended=True)
            if c is self.big:
                self.assertEqual(plan["engine"], "cover")
                self.assertEqual(plan["period"], 2)
                self.assertFalse(fc.metadata["identical_masses"])
                self.assertEqual(plan["subengine"], mosaic.plan(self.a, fast)["engine"])
                check(ref, mosaic.calculate(c, self.net("cover")), extended=True)
            else:
                self.assertNotEqual(plan["engine"], "cover")
                with self.assertRaises(Unsupported):
                    mosaic.plan(c, self.net("cover"))

    def test_cover_against_direct_repeated_cell_energy(self):
        from tests.geometry_cases import structure

        a = structure("wire").to_ase().repeat((2, 1, 1))
        net = self.net()
        fc = mosaic.calculate(a, net)
        self.assertEqual(fc.metadata["engine"], "cover")
        self.assertTrue(mosaic.validate(fc, net, method="direct")["passed"])

    def test_routes_and_strict(self):
        from mosaic._accelerate import Unsupported
        from tests._compare import check

        ref = mosaic.calculate(self.a, self.net("off"))
        for mode in ("joint", "invariant", "rows"):
            with self.subTest(mode=mode):
                net = self.net(mode)
                self.assertEqual(mosaic.plan(self.a, net)["engine"], mode)
                check(ref, mosaic.calculate(self.a, net), extended=True)
        with self.assertRaises(Unsupported):
            mosaic.plan(self.a, self.net("cuda"))
        with self.assertRaises(MemoryError):
            mosaic.plan(self.a, self.net(workspace_bytes=4194304))

    def test_mutation_disables_automatic_reduction(self):
        net = self.net()
        handle = net.model.register_forward_hook(lambda *args: None)
        try:
            forecast = mosaic.plan(self.big, net)
            self.assertEqual(forecast["acceleration_status"], "fallback")
            self.assertIn(forecast["acceleration_fallback"], mosaic.execution_summary(forecast))
            actual = mosaic.calculate(self.big, net)
            self.assertEqual(mosaic.execution_summary(actual), mosaic.execution_summary(forecast))
        finally:
            handle.remove()
        self.assertEqual(mosaic.plan(self.big, net)["engine"], "cover")

    def test_never_retry_failed_derivative(self):
        from mosaic._accelerate import Unsupported

        net = self.net("joint")
        with (
            patch("mosaic._accelerate.affine.response", side_effect=Unsupported("fault")),
            patch.object(net, "_baseline_build") as other,
        ):
            with self.assertRaisesRegex(Unsupported, "fault"):
                mosaic.calculate(self.a, net)
            other.assert_not_called()


@unittest.skipUnless(find_spec("torch"), "requires torch")
class SpectrumFallback(unittest.TestCase):
    def test_bounds_and_close(self):
        from mosaic.gpu import Spectrum, Unavailable

        with Spectrum(device="cpu") as solver:
            self.assertEqual(solver._choose(24, 512, 512)["engine"], "numpy")
            self.assertEqual(solver._choose(3, 10, 10)["fallback"], "small host workload")
        with self.assertRaises(RuntimeError):
            solver._choose(3, 10, 10)
        with Spectrum(device="cpu", mode="gpu") as solver, self.assertRaises(Unavailable):
            solver._choose(24, 512, 512)
