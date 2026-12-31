"""Hardware-independent checks of logical device discovery and placement."""

import io
import json
import os
import sys
import unittest
from contextlib import contextmanager, redirect_stdout
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mosaic
from mosaic import backends, cli


def fake_torch(count, *, current=0, version="12.8"):
    cuda = SimpleNamespace(
        is_available=Mock(return_value=count > 0),
        device_count=Mock(return_value=count),
        get_arch_list=Mock(return_value=[]),
        get_device_properties=Mock(
            side_effect=lambda i: SimpleNamespace(name=f"GPU {i}", major=8, minor=6)
        ),
        is_initialized=Mock(return_value=True),
        current_device=Mock(return_value=current),
    )
    return SimpleNamespace(
        cuda=cuda,
        version=SimpleNamespace(cuda=version, hip=None),
        __version__="2.10.0",
        device=lambda name: SimpleNamespace(index=int(name.split(":")[1]) if ":" in name else None),
    )


class Devices(unittest.TestCase):
    def setUp(self):
        # Physical ordinals, order and number are deliberately unrelated to
        # the runtime's logical list. A probe must use the latter.
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7,4,3"))

    def probe(self, torch):
        with patch.dict(sys.modules, torch=torch):
            return mosaic.device_info()

    def test_cpu_reasons(self):
        for torch, status in [
            (None, "missing_torch"),
            (fake_torch(0, version=None), "cpu_only"),
            (fake_torch(0), "unavailable"),
        ]:
            info = self.probe(torch)
            self.assertEqual(info["status"], status)
            self.assertEqual(info["default"], "cpu")
            self.assertEqual(info["cuda"], [])
            self.assertTrue(info["reason"])
        torch = fake_torch(1, version=None)
        torch.version.hip = "6.1"
        self.assertEqual(self.probe(torch)["status"], "rocm")
        torch.version.hip = None
        torch.backends = SimpleNamespace(mps=SimpleNamespace(is_built=lambda: True))
        self.assertEqual(self.probe(torch)["status"], "non_cuda")
        torch.cuda.is_available.assert_not_called()

    def test_mask_and_driver_errors(self):
        torch = fake_torch(1)
        for value in ("", "-1"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=value):
                self.assertEqual(self.probe(torch)["status"], "hidden")
        torch.cuda.is_available.assert_not_called()
        torch.cuda.is_available.side_effect = RuntimeError("driver initialization failed")
        info = self.probe(torch)
        self.assertEqual(info["default"], "cpu")
        self.assertIn("driver initialization failed", info["reason"])
        self.assertEqual(info["status"], "error")

    def test_logical_devices_and_current_selection(self):
        for count in [1, 2, 5]:
            info = self.probe(fake_torch(count, current=count - 1))
            self.assertEqual(info["status"], "available")
            self.assertEqual(info["default"], f"cuda:{count - 1}")
            self.assertEqual(
                [r["device"] for r in info["cuda"]], [f"cuda:{i}" for i in range(count)]
            )
            self.assertEqual(info["cuda"][0]["name"], "GPU 0")
            self.assertEqual(info["cuda"][0]["max_phonon_atoms"], 85)

    def test_preserve_logical_indices_if_a_device_fails(self):
        torch = fake_torch(2)
        torch.cuda.get_device_properties.side_effect = [
            RuntimeError("offline"),
            SimpleNamespace(name="Old GPU", major=5, minor=2),
        ]
        info = self.probe(torch)
        self.assertEqual(info["default"], "cuda:1")
        self.assertEqual(info["cuda"][0]["device"], "cuda:1")
        self.assertEqual(info["cuda"][0]["max_phonon_atoms"], 0)
        self.assertIn("offline", info["reason"])

    def test_unsupported_cuda_build_and_forward_compatible_targets(self):
        torch = fake_torch(1)
        for targets, status in [
            (["sm_75", "sm_89"], "incompatible"),
            (["sm_80"], "available"),
            (["sm_86"], "available"),
            (["sm_75", "compute_75"], "available"),
            (["unknown"], "available"),
        ]:
            torch.cuda.get_arch_list.return_value = targets
            report = self.probe(torch)
            self.assertEqual(report["status"], status)
            if status == "incompatible":
                self.assertEqual(report["default"], "cpu")
                self.assertIn("sm_86", report["reason"])

    def test_cli_matches_python(self):
        for torch in [fake_torch(1), fake_torch(0, version=None), None]:
            with patch.dict(sys.modules, torch=torch):
                report = mosaic.device_info()
                with redirect_stdout(io.StringIO()) as stream:
                    cli.main(["devices", "--json"])
                reply = json.loads(stream.getvalue())
                self.assertEqual(reply["schema"], "mosaic.cli/1")
                self.assertEqual(reply["command"], "devices")
                self.assertTrue(reply["ok"])
                self.assertEqual(reply["result"], report)
                with redirect_stdout(io.StringIO()) as stream:
                    cli.main(["devices"])
                self.assertIn(sys.executable, stream.getvalue())
                self.assertIn(report["reason"] or "cuda:0", stream.getvalue())
                self.assertNotIn("cuda:1", stream.getvalue())

    def test_auto_and_explicit_placement(self):
        factory = SimpleNamespace(MACE=lambda source, **options: options["device"])
        self.enterContext(patch.object(backends, "import_module", return_value=factory))
        for torch, expected in [(fake_torch(0), "cpu"), (fake_torch(2, current=1), "cuda:1")]:
            with patch.dict(sys.modules, torch=torch):
                self.assertEqual(backends._construct("mace", None, {"device": "cpu"}), "cpu")
                torch.cuda.is_available.assert_not_called()
                self.assertEqual(backends._construct("mace", None, {"device": "auto"}), expected)
                with self.assertRaisesRegex(ValueError, "unavailable.*mosaic devices"):
                    backends._construct("mace", None, {"device": "cuda:2"})
                with self.assertRaisesRegex(ValueError, "cuda:256 is unavailable") as error:
                    backends._construct("mace", None, {"device": "cuda:256"})
                self.assertEqual(
                    cli._model_cli._error(error.exception, "plan")["code"], "device_unavailable"
                )

    def test_explicit_request_rejects_an_incompatible_gpu_before_loading(self):
        torch = fake_torch(2, current=0)
        torch.cuda.get_arch_list.return_value = ["sm_86"]
        torch.cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(
            name=f"GPU {i}", major=8 if i else 7, minor=6 if i else 5
        )
        factory = SimpleNamespace(MACE=Mock())
        with (
            patch.dict(sys.modules, torch=torch),
            patch.object(backends, "import_module", return_value=factory),
        ):
            for device in ("cuda", "cuda:0"):
                with self.assertRaisesRegex(ValueError, "sm_75"):
                    backends._construct("mace", None, {"device": device})
            factory.MACE.assert_not_called()
            backends._construct("mace", None, {"device": "auto"})
            factory.MACE.assert_called_once_with(None, device="cuda:1")
            backends._construct("mace", None, {"device": "cuda:1"})
            self.assertEqual(factory.MACE.call_count, 2)

    @unittest.skipUnless(find_spec("torch"), "needs optional PyTorch, no GPU required")
    def test_planner_and_execution_restore_callers_device(self):
        import torch

        from mosaic._accelerate.policy import Policy
        from mosaic.gpu._build import Planner

        selected = []

        @contextmanager
        def device(index):
            selected.append(index)
            try:
                yield
            finally:
                selected.pop()

        card = torch.device("cuda:1")
        graph = SimpleNamespace(degree=2, edges=[[1]])
        net = SimpleNamespace(name="mace", device=card, _support=lambda _: (graph, 0.1))

        geometry = object()

        def prepare(support, *, crystal):
            self.assertEqual(selected, [card])
            self.assertIs(crystal, geometry)
            self.assertIs(support[0], graph)
            return "prepared"

        def execute(crystal, prepared):
            self.assertEqual(selected, [card])
            self.assertIs(crystal, geometry)
            self.assertEqual(prepared, "prepared")
            raise ArithmeticError("stop here")

        with (
            patch("mosaic._accelerate.policy.check"),
            patch.object(torch.cuda, "device", device),
            patch.object(Planner, "prepare", side_effect=prepare),
            patch.object(Planner, "execute", side_effect=execute),
        ):
            for mode in ("auto", "cuda"):
                with self.subTest(mode=mode):
                    decision = Policy(mode, None, None).resolve(net, geometry)
                    self.assertEqual(selected, [])
                    with self.assertRaisesRegex(ArithmeticError, "stop here"):
                        decision.run()
                    self.assertEqual(selected, [])
