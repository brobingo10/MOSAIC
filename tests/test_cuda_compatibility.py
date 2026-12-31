"""CUDA placement and preflight regressions. No physical GPU needed."""

import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from mosaic import backends
from tests.test_devices import fake_torch


class Placement(unittest.TestCase):
    def test_bare_cuda_binds_current_logical_device(self):
        factory = SimpleNamespace(MACE=lambda source, **options: options["device"])
        torch = fake_torch(2, current=1)
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7,3"),
            patch.dict(sys.modules, torch=torch),
            patch.object(backends, "import_module", return_value=factory),
        ):
            self.assertEqual(backends._construct("mace", None, {"device": "cuda"}), "cuda:1")
            self.assertEqual(backends._construct("mace", None, {"device": "cuda:0"}), "cuda:0")
            self.assertEqual(backends._construct("mace", None, {"device": "auto"}), "cuda:1")


@unittest.skipUnless(find_spec("torch"), "requires PyTorch, CPU builds suffice")
class Capabilities(unittest.TestCase):
    def setUp(self):
        import torch

        from mosaic.gpu import _build, _runtime

        self.torch, self.build, self.rt = torch, _build, _runtime
        self.cc = (8, 6)
        self.warp = 32
        self.enterContext(patch.object(torch.version, "cuda", "12.6"))
        self.enterContext(patch.object(torch.version, "hip", None))
        self.deterministic = self.enterContext(
            patch.object(torch, "are_deterministic_algorithms_enabled", return_value=False)
        )
        self.cuda = self.enterContext(patch.object(torch, "cuda"))
        self.cuda.is_available.return_value = True
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.current_device.return_value = 1
        self.cuda.get_device_capability.side_effect = lambda *args: self.cc
        self.cuda.get_device_properties.side_effect = lambda dev: SimpleNamespace(
            warp_size=self.warp
        )
        self.net = SimpleNamespace(
            name="nequip",
            device=torch.device("cuda:1"),
            _intact=lambda: True,
            model=SimpleNamespace(parameters=list, buffers=list),
            affine=True,
            center_first=True,
        )

    def test_device_features_and_pinned_adapters(self):
        for name in ("mace", "nequip"):
            self.net.name = name
            for cc in ((6, 0), (7, 5), (8, 6), (9, 0), (10, 0), (12, 1)):
                self.cc = cc
                self.assertEqual(self.build._identity(self.net), self.net.device)
        for name in ("tace", "sevennet"):
            self.net.name = name
            with self.assertRaisesRegex(self.rt.Unavailable, "unqualified GPU"):
                self.build._identity(self.net)
        self.cc = (12, 0)
        with self.assertRaisesRegex(self.rt.Unavailable, "unqualified GPU"):
            self.build._identity(self.net)
        self.torch.version.cuda = "12.8"
        self.assertEqual(self.build._identity(self.net), self.net.device)

    def test_rejections_are_specific(self):
        def reject(message):
            with self.assertRaisesRegex(self.rt.Unavailable, message):
                self.build._identity(self.net)

        self.cc = (5, 3)
        reject("FP64 atomicAdd")
        self.cc = (8, 6)
        self.warp = 64
        reject("32-thread warps")
        self.warp = 32
        self.deterministic.return_value = True
        reject("order-dependent")
        self.deterministic.return_value = False
        self.cuda.is_current_stream_capturing.return_value = True
        reject("stream capture")
        self.cuda.is_current_stream_capturing.return_value = False
        self.cuda.current_device.return_value = 0
        reject("select the model")
        self.cuda.current_device.return_value = 1
        self.net.model.buffers = lambda: [SimpleNamespace(device=self.torch.device("cuda:0"))]
        reject("restored model device")
        self.cuda.get_per_process_memory_fraction = None
        reject("allocator limit")
        self.torch.version.hip = "6.0"
        reject("NVIDIA CUDA")

    def test_torch_scope(self):
        from mosaic._accelerate.eligibility import cuda_ifc_torch

        allowed = ("2.9.1+cu128", "2.11.0", "2.11.0+cu128")
        for release in (*allowed, "2.9.0+cu128", "2.12.0", "2.11.0a0"):
            with patch.object(self.torch, "__version__", release):
                for name in ("mace", "nequip", "sevennet", "tace", "schnet"):
                    for kind in ("cuda", "cpu"):
                        net = SimpleNamespace(name=name, device=self.torch.device(kind))
                        self.assertEqual(
                            cuda_ifc_torch(net),
                            name in ("mace", "nequip") and kind == "cuda" and release in allowed,
                        )

    def test_operator_and_restoration_guards_survive_new_torch(self):
        from mosaic._accelerate import Unsupported, eligibility

        net = self.net
        net._restored = eligibility.environment(net)
        net._frozen = ("unchanged",)
        native = SimpleNamespace(**{eligibility.ADAPTERS[net.name].class_name: type(net)})
        packages = dict(eligibility.QUALIFIED[net.name])
        with (
            patch.object(self.torch, "__version__", "2.9.1+cu128"),
            patch.object(eligibility, "import_module", return_value=native),
            patch.object(eligibility, "state_signature", return_value=net._frozen),
            patch("importlib.metadata.version", side_effect=packages.__getitem__),
        ):
            eligibility.check(net)
            with (
                patch.dict(packages, e3nn="0.6.1"),
                self.assertRaisesRegex(Unsupported, "operator version"),
            ):
                eligibility.check(net)
            with (
                patch.object(self.torch, "is_autocast_enabled", return_value=True),
                self.assertRaisesRegex(Unsupported, "FP64"),
            ):
                eligibility.check(net)
            with self.torch.inference_mode(), self.assertRaisesRegex(Unsupported, "FP64"):
                eligibility.check(net)
            net._frozen = ("changed",)
            with self.assertRaisesRegex(Unsupported, "changed since restoration"):
                eligibility.check(net)

    def test_allocator_headroom(self):
        from mosaic.gpu import _plan

        m = _plan.MIB
        self.cuda.mem_get_info.return_value = 100 * m, 2000 * m
        self.cuda.memory_reserved.return_value = 500 * m
        self.cuda.memory_allocated.return_value = 200 * m
        self.cuda.get_per_process_memory_fraction.return_value = 0.25
        self.assertEqual(_plan.available(self.net.device), (255 - 64) * m)
        self.cuda.get_per_process_memory_fraction.return_value = 1
        self.assertEqual(_plan.available(self.net.device), (340 - 64) * m)
        self.cuda.get_per_process_memory_fraction.return_value = 0.1
        self.assertEqual(_plan.available(self.net.device), 0)

    def test_policy_preflight_boundary(self):
        from mosaic._accelerate import Unsupported, policy

        net = self.net
        net.depth = 2
        net._support = lambda _: (SimpleNamespace(degree=1, edges=[[0]]), 0.5)
        net._baseline_plan = lambda *_: {"engine": "edge"}
        net._baseline_build = Mock(return_value=SimpleNamespace(metadata={}))
        auto = policy.Policy("auto", None, None)
        atoms = [1, 2]
        with (
            patch.object(policy, "check"),
            patch.object(self.build.Planner, "prepare") as prepare,
            patch.object(self.build.Planner, "execute") as execute,
        ):
            prepare.side_effect = self.rt.Unavailable("NVRTC cannot target sm_86")
            fallback = auto.resolve(net, atoms)
            self.assertIn("sm_86", fallback.describe()["acceleration_fallback"])
            self.assertIn("sm_86", fallback.run().metadata["acceleration_fallback"])
            with self.assertRaisesRegex(Unsupported, "sm_86"):
                policy.Policy("cuda", None, None).resolve(net, atoms)
            for workspace, host in ((1, None), (None, 1)):
                with self.assertRaisesRegex(MemoryError, "unpriced fallback"):
                    policy.Policy("auto", workspace, host).resolve(net, atoms)
            prepare.side_effect = MemoryError("NVRTC out of memory")
            with self.assertRaisesRegex(MemoryError, "NVRTC"):
                auto.resolve(net, atoms)
            prepare.side_effect = None
            for error in (ArithmeticError, RuntimeError, MemoryError, self.rt.Unavailable):
                execute.side_effect = error("late")
                with self.assertRaisesRegex(error, "late"):
                    auto.resolve(net, atoms).run()
            net._baseline_build.assert_called_once()


@unittest.skipUnless(find_spec("torch"), "requires PyTorch, CPU builds suffice")
class Compiler(unittest.TestCase):
    def setUp(self):
        from mosaic.gpu import _runtime

        self.rt = _runtime

        def put(ptr, value):
            ptr._obj.value = value
            return 0

        def arches(out):
            out[:] = [75, 86, 90, 120]
            return 0

        self.driver = MagicMock()
        self.driver.cuDriverGetVersion.side_effect = lambda ptr: put(ptr, 13020)
        self.nv = SimpleNamespace(
            _name="libnvrtc.so.12",
            nvrtcVersion=lambda a, b: put(a, 12) or put(b, 8),
            nvrtcGetNumSupportedArchs=lambda n: put(n, 4),
            nvrtcGetSupportedArchs=arches,
            nvrtcGetCUBINSize=lambda _, ptr: put(ptr, 8),
            nvrtcGetCUBIN=lambda *_: 0,
            nvrtcCreateProgram=lambda *_: 0,
            nvrtcCompileProgram=Mock(return_value=0),
            nvrtcDestroyProgram=Mock(return_value=0),
        )

    def test_real_target_required(self):
        with patch.object(self.rt.torch.version, "cuda", "12.6"):
            info = self.rt._target(self.nv, self.driver, 8, 6)
        self.assertEqual(info["target"], "sm_86")
        self.assertEqual(
            (info["driver_api"], info["nvrtc"], info["torch_cuda"]), (13020, "12.8", "12.6")
        )
        with self.assertRaisesRegex(self.rt.Unavailable, "NVRTC 12.8 cannot target sm_89"):
            self.rt._target(self.nv, self.driver, 8, 9)
        del self.nv.nvrtcGetCUBIN
        with self.assertRaisesRegex(self.rt.Unavailable, "CUBIN generation"):
            self.rt._target(self.nv, self.driver, 8, 6)
        del self.nv.nvrtcGetSupportedArchs
        with self.assertRaisesRegex(self.rt.Unavailable, "architecture discovery"):
            self.rt._target(self.nv, self.driver, 8, 6)

    def test_toolkit_search(self):
        rt = self.rt
        for major, folder in ((12, "cuda_nvrtc"), (13, "cu13")):
            target = f"libnvrtc.so.{major}"
            path = Path(rt.torch.__file__).resolve().parents[1] / "nvidia" / folder / "lib" / target

            def load(name, path=path):
                if name != str(path):
                    raise OSError
                return name

            with (
                patch.object(rt.torch.version, "cuda", f"{major}.0"),
                patch.object(rt.ct, "CDLL", side_effect=load) as link,
            ):
                names = ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so")
                self.assertEqual(rt.library("cuda_nvrtc", "NVRTC", names), str(path))
                self.assertTrue(all(call.args[0].endswith(target) for call in link.call_args_list))
                link.side_effect = OSError
                with self.assertRaisesRegex(rt.Unavailable, "missing NVRTC"):
                    rt.library("cuda_nvrtc", "NVRTC", names)

    def test_module_errors_and_cleanup(self):
        rt = self.rt
        d = self.driver
        d.cuModuleLoadData.return_value = 0
        d.cuModuleUnload.return_value = 0
        d.cuModuleGetFunction.return_value = 0
        d.cuFuncGetAttribute.return_value = 0  # leaves max block size at zero
        with (
            patch.object(rt.torch.cuda, "current_device", return_value=1),
            patch.object(rt.torch.cuda, "get_device_capability", return_value=(8, 6)),
            patch.object(rt, "library", return_value=self.nv),
            patch.object(rt, "_driver", return_value=d),
        ):
            with self.assertRaisesRegex(rt.Unavailable, "threads per block"):
                rt._Module("images.cu", 42)
            d.cuModuleGetFunction.return_value = 500
            with self.assertRaisesRegex(rt.Unavailable, "cannot load kernel"):
                rt._Module("images.cu", 42)
            self.assertEqual(d.cuModuleUnload.call_count, 2)
            for status in (200, 209, 2, 700):
                d.cuModuleLoadData.return_value = status
                error = rt.Unavailable if status in (200, 209) else RuntimeError
                with self.assertRaisesRegex(error, str(status)):
                    rt._Module("images.cu", 42)
            self.nv.nvrtcCompileProgram.return_value = 1
            with self.assertRaisesRegex(MemoryError, "NVRTC"):
                rt._Module("images.cu", 42)
            self.assertEqual(self.nv.nvrtcDestroyProgram.call_count, 7)
            self.assertEqual(d.cuModuleUnload.call_count, 2)


@unittest.skipUnless(os.getenv("MOSAIC_TEST_CUDA") == "1", "opt in to CUDA")
class LiveRuntime(unittest.TestCase):
    def test_fp64_atomic_scatter_on_side_stream(self):
        import torch

        from mosaic.gpu._runtime import module, tensors

        dev = torch.device("cuda", torch.cuda.current_device())
        side = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(side):
            # Two independent contributions to the same nine components.
            # Includes representable values that a float32 cast would lose.
            values = [1.0 + 2**-40, 2**-1074, 2**-1000] * 3
            packet = torch.tensor(values * 2, device=dev, dtype=torch.float64)
            grid = torch.zeros(9, device=dev, dtype=torch.float64)
            left = torch.zeros(2, device=dev, dtype=torch.long)
            right = torch.zeros_like(left)
            tensors(dev, (torch.float64, (packet, grid)), (torch.long, (left, right)))
            kernel = module("images.cu")
            self.assertIs(kernel, module("images.cu"))
            kernel.launch(
                "scatter",
                (1, 3, 2),
                (128, 1, 1),
                grid,
                left,
                right,
                packet,
                3,
                3,
                3,
                9,
                1,
                1,
                1.0,
            )
            self.assertEqual(grid.tolist(), [2 * v for v in values])
            self.assertEqual(torch.cuda.current_stream(), side)

    def test_physical_buffers(self):
        import torch

        from mosaic.gpu._runtime import tensors

        device = torch.device("cuda", torch.cuda.current_device())
        values = torch.zeros(12, dtype=torch.float64, device=device)

        def check(*args):
            tensors(device, (torch.float64, args))

        check(values[:4], values[4:8], values[8:])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check(values[1:6], values[5:])
        for bad in (
            values[1:1],
            values.float(),
            values[::2],
            values.cpu(),
            values.clone().requires_grad_(),
            values._neg_view(),
        ):
            with self.assertRaisesRegex(ValueError, "physical CUDA tensor"):
                check(bad)

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_MACE") == "1", "requires MACE-OMAT")
    def test_split(self):
        from tests.test_cuda_split import strip

        self.check_limits("mace", strip(5), "split", "split")

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_NEQUIP") == "1", "requires NequIP-S")
    def test_receiver_lists(self):
        from tests.test_cuda_scatter import periodic

        self.check_limits("nequip", periodic(True), "receiver_lists", "receiver")

    def check_limits(self, family, atoms, route, key):
        import torch

        import mosaic
        from mosaic import models
        from mosaic.gpu import forecast

        # The caller can select bare cuda and change streams between calls.
        dev = torch.device("cuda", torch.cuda.current_device())
        net = mosaic.load_backend(family, device="cuda")
        self.assertEqual(net.device, dev)
        original = mosaic.plan(atoms, net)
        self.assertEqual(original["cuda_route"], route)
        original["cuda_runtime"]["compute_capability"][0] = -1
        budget = original["admission_bytes"]
        host = original["host_admission_bytes"]
        full = budget - original[f"{key}_workspace_bytes"]
        self.assertEqual(forecast(atoms, net)["preferred"]["admission_bytes"], full)
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            fit = mosaic.load_backend(
                family, device="cuda", workspace_bytes=budget, host_table_limit=host
            )
            plan = models.execution_report(mosaic.plan(atoms, fit))
            built = models.execution_report(mosaic.calculate(atoms, fit))
            self.assertEqual(torch.cuda.current_stream(), stream)
            for report in (plan, built):
                self.assertEqual(report["cuda_route"], route)
                self.assertEqual(report["memory"]["admission_bytes"], budget)
                self.assertEqual(report["device"], str(dev))
                self.assertEqual(
                    report["cuda_runtime"]["compute_capability"],
                    list(torch.cuda.get_device_capability(dev)),
                )
            self.assertEqual(plan["optimization"], built["optimization"])
        stream.synchronize()
        no_index = mosaic.load_backend(family, device="cuda", host_table_limit=host - 1)
        reduced = mosaic.plan(atoms, no_index)
        self.assertNotIn("receiver_index", reduced)
        self.assertEqual(reduced["host_admission_bytes"], original["host_table_bytes"])
        if family == "mace":
            # The same split fits without the shared receiver tables.
            self.assertEqual(reduced["cuda_route"], "split")
            self.assertNotIn("optimization_reason", reduced)
        else:
            self.assertEqual(reduced["cuda_route"], "full_list")
            self.assertIn("host", reduced["optimization_reason"])
        narrow = mosaic.load_backend(family, device="cuda", workspace_bytes=full)
        plan = models.execution_report(mosaic.plan(atoms, narrow))
        self.assertEqual(plan["cuda_route"], "full_list")
        self.assertIn("workspace", plan["optimization_reason"])
        self.assertNotIn("optimization", plan)
        self.assertEqual(plan["memory"]["admission_bytes"], full)
        with self.assertRaisesRegex(MemoryError, "dense host IFC arrays"):
            mosaic.plan(
                atoms,
                mosaic.load_backend(
                    family, device="cuda", host_table_limit=original["host_table_bytes"] - 1
                ),
            )
