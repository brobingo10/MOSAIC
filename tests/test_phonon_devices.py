"""Saved-IFC device selection, checked Fourier assembly and CLI transport."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import IFCs, mesh
from mosaic.bands import band_structure
from mosaic.phonons import DeviceUnavailable, evaluate
from tests.test_phonon_bands_cli import MANUAL, invoke
from tests.test_spectrum import fixture


def probes():
    q = np.array([0.137, -0.249, 0.351])
    return np.array([q, -q, q + [1, 0, -2], [0, 0, 0], [1e-12, -1e-14, 0]])


class DeviceSelection(unittest.TestCase):
    def test_cpu_without_torch(self):
        fc = fixture(2)
        with patch.dict(sys.modules, {"torch": None, "mosaic.gpu._fourier": None}):
            default = band_structure(fc, MANUAL)
            self.assertEqual(default.execution["requested_device"], "cpu")
            for device in ("cpu", "auto"):
                got = band_structure(fc, MANUAL, device=device)
                np.testing.assert_array_equal(got.frequencies, default.frequencies)
                self.assertEqual(got.segments, default.segments)
                self.assertEqual(got.ticks, default.ticks)
                self.assertEqual(got.execution["selected_device"], "cpu")
                self.assertEqual(bool(got.execution["fallback_reason"]), device == "auto")
            with self.assertRaisesRegex(ImportError, "PyTorch"):
                evaluate(fc, probes(), device="cuda:0")
            with patch("mosaic.phonons._cpu_reason", return_value=None):
                result = evaluate(fc, probes(), device="auto")
                self.assertIn("PyTorch", result.execution["fallback_reason"])

    def test_options_shapes_and_limits(self):
        fc = fixture(2)
        for kw in [
            {"device": "gpu"},
            {"device": "cuda:-1"},
            {"device": 1},
            {"batch": True},
            {"workspace_bytes": 0},
            {"workspace_bytes": False},
            {"fourier": "fast"},
            {"gauge": "unknown"},
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                evaluate(fc, probes(), **kw)
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate(fc, [np.nan, 0, 0], device="cuda")
        for q in (probes()[0], probes()[::-1, None, :]):
            r = evaluate(fc, q, gauge="position", batch=2)
            self.assertEqual(r.frequencies.shape, (*q.shape[:-1], 6))
            np.testing.assert_array_equal(
                r.frequencies, fc.frequencies(q, gauge="position", batch=2)
            )
            np.testing.assert_allclose(r.frequencies, fc.frequencies(q), atol=1e-12, rtol=0)
        big = fixture(86)
        with self.assertRaisesRegex(DeviceUnavailable, "258.*256"):
            big.frequencies(probes()[0], device="cuda")
        self.assertIn("96", evaluate(big, probes()[0], device="auto").execution["fallback_reason"])

    def test_tiled_cpu_checks_late_invalid_matrix(self):
        fc = fixture(84)
        q = probes()
        ref = np.linalg.eigvalsh(fc.dynamical_matrix(q))
        nu = fc.frequencies(q)
        np.testing.assert_allclose(nu * abs(nu), ref, atol=1e-11, rtol=0)
        d = fc.dynamical_matrix(q)
        d[-1, 0, 1] += 1
        with (
            patch.object(IFCs, "dynamical_matrix", return_value=d),
            self.assertRaisesRegex(ValueError, "Hermitian"),
        ):
            fc.frequencies(q)


class DeviceCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.arc = root / "demo.npz"
        self.out = root / "out.csv"
        self.q = root / "q"
        fixture(2).save(self.arc)
        np.savetxt(self.q, probes())

    def reply(self, cmd, *args, error=None):
        status, out, err = invoke(cmd, self.arc, *args, "--json")
        self.assertNotIn("Traceback", err)
        self.assertEqual(len(out.splitlines()), 1)
        data = json.loads(out)
        self.assertEqual(data["schema"], "mosaic.cli/1")
        self.assertEqual(data["command"], cmd)
        self.assertEqual(status, 2 if error else 0, data)
        self.assertEqual(data["ok"], error is None)
        if error:
            self.assertIsNone(data["result"])
            self.assertEqual(data["error"]["code"], error, data)
            self.assertTrue(data["error"]["hint"])
        return data["result"]

    def test_devices_and_csv(self):
        for cmd, params in [
            ("bands", ["--path", MANUAL]),
            ("phonons", ["--q", 0, 0, 0]),
            ("phonons", ["--file", self.q]),
        ]:
            meta = self.reply(cmd, *params, "--device", "auto", "--batch", 3)["execution"]
            self.assertEqual(meta["requested_device"], "auto")
            self.assertEqual(meta["selected_device"], "cpu")
            self.assertTrue(meta["fallback_reason"])
            self.assertEqual(meta["fourier"], "numpy")
            self.assertEqual(meta["eigensolver"], "numpy")
            self.assertEqual(meta["batch"], 1 if "--q" in params else 3)
            a = invoke(cmd, self.arc, *params)
            b = invoke(cmd, self.arc, *params, "--device", "cpu")
            self.assertEqual(a, b)
            self.assertEqual(a[0], 0)
            self.assertTrue(a[1].startswith("segment," if cmd == "bands" else "qx,"))
            with patch.dict(sys.modules, {"mosaic.gpu._fourier": None}):
                self.reply(
                    cmd, *params, "--device", "cuda", "-o", self.out, error="missing_dependency"
                )
            self.assertFalse(self.out.exists())
            self.reply(cmd, *params, "--device", "cuda:x", error="invalid_arguments")
            self.reply(cmd, *params, "--batch", "bad", error="invalid_arguments")
            self.reply(cmd, *params, "--workspace-bytes", "-1", error="invalid_arguments")

    def test_mesh_and_protected_files(self):
        params = ["--mesh", 2, 3, 4]
        with patch.object(IFCs, "frequencies", side_effect=AssertionError):
            data = self.reply("phonons", *params, "-o", self.out, "--device", "auto")
        self.assertEqual(data["execution"]["fourier"], "numpy_fft")
        self.assertEqual(data["execution"]["batch"], 12)
        self.assertEqual(data["points"], 24)
        before = self.out.read_bytes()
        np.testing.assert_array_equal(
            np.loadtxt(io.BytesIO(before), delimiter=",", skiprows=1)[:, :3], mesh([2, 3, 4])
        )
        self.reply("phonons", *params, "--device", "cuda:0", error="invalid_arguments")
        self.reply("phonons", *params, "-o", self.out, error="output_exists")
        self.assertEqual(before, self.out.read_bytes())
        with patch("numpy.savetxt", side_effect=OSError("disk full")):
            dest = self.out.with_name("new.csv")
            self.reply("phonons", *params, "-o", dest, error="io_error")
            self.assertFalse(dest.exists())

    def test_failure_transport(self):
        for exc, code in [
            (DeviceUnavailable("visibility"), "device_unavailable"),
            (MemoryError("budget"), "memory_error"),
            (ArithmeticError("solver"), "calculation_failed"),
        ]:
            with patch("mosaic.bands.evaluate", side_effect=exc):
                self.reply("bands", "--path", MANUAL, "-o", self.out, error=code)
                self.assertFalse(self.out.exists())


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class FourierChecks(unittest.TestCase):
    def check_matrices(self, device):
        import torch

        from mosaic.gpu._fourier import _Fourier, _Table

        for sites in (1, 2, 11, 32):
            fc = fixture(sites)
            if sites == 11:
                fc = IFCs(fc.crystal, fc.R, np.asfortranarray(fc.B))
            points = probes()[::-1]
            for gauge in ("cell", "position"):
                table = _Table(fc, gauge)
                self.assertEqual(table.resident, 0)
                table.upload(fc, device)
                fill = _Fourier(table, points, 2)
                tensors = [
                    x
                    for obj in (fill, table)
                    for x in vars(obj).values()
                    if isinstance(x, torch.Tensor)
                ]
                self.assertEqual(
                    sum((x.nbytes + 511) // 512 * 512 for x in tensors), table.buffer_bytes(2)
                )
                a = torch.empty((2, sites * 3, sites * 3), dtype=torch.complex128, device=device)
                for first in (0, 2, 4):
                    sl = slice(first, first + 2)
                    h = a[: len(points[sl])]
                    fill.fill(sl, h)
                    expected = fc.hessian(points[sl], gauge=gauge)
                    np.testing.assert_allclose(h.cpu().numpy(), expected, rtol=0, atol=1e-11)
                self.assertGreater(abs(expected.imag).max(), 1e-5)

    def test_tensor_fourier_on_cpu(self):
        self.check_matrices("cpu")

    def test_dispatch_cost_and_stack(self):
        import torch

        from mosaic.phonons import _cpu_reason

        with patch.object(torch.cuda, "is_initialized", return_value=False):
            self.assertTrue(_cpu_reason(12, 4096))
            self.assertIsNone(_cpu_reason(96, 16384))
        with patch.object(torch.cuda, "is_initialized", return_value=True):
            self.assertTrue(_cpu_reason(96, 1))
            self.assertIsNone(_cpu_reason(12, 4096))
            self.assertTrue(_cpu_reason(99, 32768))

    def test_workspace_tail_and_boundaries(self):
        import torch

        from mosaic.gpu import Spectrum, Unavailable
        from mosaic.gpu._fourier import _Table
        from mosaic.gpu._spectrum import WorkspaceError, _bytes

        dev = torch.device("cuda:0")

        def scratch(k, n):
            return (8192 if k == 1 else 1024, k * 64)

        with (
            patch("mosaic.gpu._spectrum.current", return_value=dev),
            patch("mosaic.gpu._spectrum.available", return_value=1 << 30),
            patch("mosaic.gpu._spectrum.module"),
            patch("mosaic.gpu._spectrum.Solver") as ctor,
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
            patch.object(torch.version, "cuda", "12.8"),
            patch.object(torch, "__version__", "2.10.0"),
        ):
            ctor.return_value.query.side_effect = scratch
            ctor.return_value.device = dev
            table = _Table(fixture(12), "position")
            required = table.buffer_bytes(4) + _bytes(36, 4, True, 8192)
            with Spectrum(mode="gpu", workspace_bytes=required) as op:
                plan = op._gpu(36, 5, 4, table)
                self.assertEqual((plan["device_scratch"], plan["host_scratch"]), (8192, 256))
                self.assertEqual(plan["buffer_bytes"], required)
                op.budget -= 1
                self.assertLess(op._gpu(36, 5, 4, table)["batch"], 4)
                op.budget = table.table_bytes
                with self.assertRaises(WorkspaceError):
                    op._gpu(36, 5, 4, table)
            with Spectrum(mode="gpu") as op:
                for n in (32, 33, 96, 97, 252, 256):
                    self.assertEqual(op._gpu(n, 5, 4)["engine"], "warp" if n <= 32 else "cusolver")
                with self.assertRaises(Unavailable):
                    op._gpu(257, 5, 4)
            with Spectrum() as op:
                self.assertEqual(op._gpu(96, 5, 4)["engine"], "cusolver")
                with self.assertRaises(Unavailable):
                    op._gpu(97, 5, 4)

    def test_refusals_and_no_runtime_retry(self):
        import torch

        from mosaic.gpu import PreparedSpectrum
        from mosaic.gpu._spectrum import WorkspaceError

        fc = fixture(2)
        with patch("mosaic.phonons._cpu_reason", return_value=None):
            with patch.object(torch.cuda, "is_available", return_value=False):
                self.assertIn(
                    "unavailable",
                    evaluate(fc, probes(), device="auto").execution["fallback_reason"],
                )
                with self.assertRaisesRegex(DeviceUnavailable, "unavailable"):
                    evaluate(fc, probes(), device="cuda")
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.version, "hip", None),
                patch.object(torch.cuda, "device_count", return_value=1),
                self.assertRaisesRegex(DeviceUnavailable, "visible"),
            ):
                evaluate(fc, probes(), device="cuda:256")
            with patch.object(PreparedSpectrum, "_plan", side_effect=WorkspaceError("budget")):
                self.assertEqual(
                    evaluate(fc, probes(), device="auto").execution["fallback_reason"], "budget"
                )
                with self.assertRaises(WorkspaceError):
                    evaluate(fc, probes(), device="cuda")
            with patch.object(PreparedSpectrum, "_plan", return_value={}):
                for failure in (
                    torch.cuda.OutOfMemoryError("runtime"),
                    ArithmeticError("runtime"),
                    MemoryError("runtime"),
                    RuntimeError("runtime"),
                ):
                    with (
                        patch.object(PreparedSpectrum, "_compute", side_effect=failure),
                        patch.object(IFCs, "_numpy_frequencies", side_effect=AssertionError),
                        self.assertRaisesRegex(type(failure), "runtime"),
                    ):
                        evaluate(fc, probes(), device="auto")
            with (
                patch.object(
                    PreparedSpectrum, "_plan", side_effect=MemoryError("actual allocation")
                ),
                self.assertRaisesRegex(MemoryError, "actual allocation"),
            ):
                evaluate(fc, probes(), device="auto")

    def test_serial_session_and_selected_context(self):
        # CPU buffers exercise the real orchestration. Stand in for the native
        # calls only, including a failure while the second context is active.
        import torch

        from mosaic.gpu import PreparedSpectrum, Spectrum
        from mosaic.gpu._fourier import _Table

        fc = fixture(2)
        q = probes()
        ref = fc.frequencies(q)
        active = []

        @contextmanager
        def select(dev):
            self.assertEqual(dev, torch.device("cuda:1"))
            active.append(dev)
            try:
                yield
            finally:
                active.pop()

        def plan(n, count, batch, table):
            self.assertTrue(active)
            return {"width": n, "count": count, "batch": batch, "device": "cpu", "engine": "warp"}

        def launch(name, grid, threads, a, *args):
            self.assertTrue(active)
            if name == "scalecheck":
                scale = args[0]
                h = a.numpy()
                np.testing.assert_allclose(h, h.conj().transpose(0, 2, 1), atol=1e-11)
                a.mul_(scale[:, None]).mul_(scale[None, :])
            else:
                self.assertEqual(name, "small_spectrum")
                args[0].copy_(torch.from_numpy(np.linalg.eigvalsh(a.numpy())))

        def upload(table, fc, dev):
            self.assertEqual(dev, torch.device("cuda:1"))
            original(table, fc, "cpu")

        original = _Table.upload
        with (
            patch.object(torch.cuda, "device", side_effect=select),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.version, "hip", None),
            patch.object(Spectrum, "_gpu", side_effect=plan),
            patch("mosaic.gpu._spectrum.module") as module,
            patch.object(_Table, "upload", autospec=True, side_effect=upload) as copies,
            patch.object(IFCs, "hessian", side_effect=AssertionError),
            PreparedSpectrum(fc, device="cuda:1") as op,
        ):
            module.return_value.launch.side_effect = launch
            np.testing.assert_allclose(op.frequencies(q, batch=2), ref, atol=1e-11, rtol=0)
            self.assertEqual(op.last["calls"], 3)
            np.testing.assert_allclose(op.frequencies(q[::-1]), ref[::-1], atol=1e-11, rtol=0)
            self.assertEqual(copies.call_count, 1)
            self.assertEqual(active, [])
            module.return_value.launch.side_effect = RuntimeError("failed launch")
            with self.assertRaisesRegex(RuntimeError, "failed launch"):
                op.frequencies(q)
            self.assertEqual(active, [])
            self.assertIsNone(op.last)
        self.assertIsNone(op._table)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            op.frequencies(q)

    def test_cuda(self):
        import torch

        from mosaic.gpu import PreparedSpectrum
        from mosaic.gpu._fourier import _Table

        if not torch.cuda.is_available() or torch.version.hip:
            self.skipTest("requires NVIDIA CUDA")
        self.check_matrices("cuda")
        device = torch.cuda.current_device()
        stream = torch.cuda.current_stream()
        other = torch.cuda.Stream()
        for sites in (2, 11, 32, 84, 85):
            fc = fixture(sites)
            q = probes()
            ref = fc.frequencies(q)
            with torch.cuda.stream(other):
                for fourier in ("cpu", "auto"):
                    result = evaluate(fc, q, device=f"cuda:{device}", batch=4, fourier=fourier)
                    self.assertEqual(
                        result.execution["fourier"], "numpy" if fourier == "cpu" else "cuda"
                    )
                    self.assertEqual(
                        result.execution["eigensolver"], "warp" if sites <= 10 else "cusolver"
                    )
                    np.testing.assert_allclose(result.frequencies, ref, rtol=0, atol=1e-10)
                    self.assertEqual(torch.cuda.current_stream(), other)
                with self.assertRaises(MemoryError):
                    evaluate(fc, q, device="cuda", workspace_bytes=1)
            with (
                patch.object(_Table, "upload", autospec=True, side_effect=_Table.upload) as upload,
                PreparedSpectrum(fc, gauge="position") as op,
            ):
                for context, points in [(nullcontext(), q), (torch.cuda.stream(other), q[::-1])]:
                    with context:
                        np.testing.assert_allclose(
                            op.frequencies(points, batch=2),
                            fc.frequencies(points),
                            rtol=0,
                            atol=1e-10,
                        )
                self.assertEqual(upload.call_count, 1)
            self.assertIsNone(op._table)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                op.frequencies(q)
        self.assertEqual(torch.cuda.current_stream(), stream)
        self.assertEqual(torch.cuda.current_device(), device)
