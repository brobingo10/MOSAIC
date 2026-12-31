"""FP64 direct Fourier products into Spectrum's private solver buffer."""

import numpy as np
import torch

from mosaic._devices import MAX_CUDA_ORDER, device_info
from mosaic.ifc import _points, _signed
from mosaic.phonons import DeviceUnavailable, FrequencyResult, _options

from ._runtime import Unavailable
from ._spectrum import Spectrum, WorkspaceError, _factor, _host_batch, _positive


def _bytes(*elements):
    """Independent FP64 allocations, rounded as in Spectrum."""
    return sum((8 * size + 511) // 512 * 512 for size in elements)


class _Table:
    """Sizes before admission, then a private snapshot on exactly one device."""

    def __init__(self, fc, gauge):
        self.t, self.n, _ = fc.B.shape
        self.atoms = self.n // 3 if gauge == "position" else 0
        self.table_bytes = _bytes(self.t * self.n**2, 3 * self.t, 3 * self.atoms)
        self.resident = 0

    def buffer_bytes(self, batch):
        # Input and reduced q, dot products, stacked cosine/sine, GEMM
        # output, optional complex basis phases. The solver owns the Hessian.
        angles = batch * max(self.t, self.atoms)
        return self.table_bytes + _bytes(
            3 * batch, 3 * batch, angles, 2 * angles, 2 * batch * self.n**2, 2 * batch * self.atoms
        )

    def upload(self, fc, device):
        def copy(a):
            return torch.tensor(np.ascontiguousarray(a, dtype=np.float64), device=device)

        r = copy(fc.R)
        if fc.B.flags.c_contiguous:
            b = copy(fc.B)
        else:
            # A Fortran-order archive can leave strided coefficient slabs.
            # Stage only a few MiB at a time, even for a large table.
            b = torch.empty(fc.B.shape, dtype=torch.float64, device=device)
            step = max(1, (4 << 20) // (8 * self.n**2))
            for first in range(0, self.t, step):
                sl = slice(first, first + step)
                b[sl].copy_(torch.from_numpy(fc.B[sl].copy(order="C")))
        b = b.view(self.t, -1)
        if self.atoms:
            self.frac = copy(fc.crystal.positions @ np.linalg.inv(fc.crystal.cell))
        self.r, self.b = r, b
        self.resident = self.table_bytes


class _Fourier:
    """Fixed-size buffers shared by all chunks, including the final short one."""

    def __init__(self, table, points, batch):
        self.table, self.points = table, points
        device = table.b.device

        def empty(*size):
            return torch.empty(size, dtype=torch.float64, device=device)

        self.q = empty(batch, 3)
        self.reduced = empty(batch, 3)
        angles = batch * max(table.t, table.atoms)
        self.angle = empty(angles)
        self.phase = empty(2 * angles)
        self.product = empty(2 * batch, table.n**2)
        if table.atoms:
            self.u = torch.empty((batch, table.atoms), dtype=torch.complex128, device=device)

    def _phase(self, q, vectors):
        count, width = len(q), len(vectors)
        size = count * width
        angle = self.angle[:size].view(count, width)
        phase = self.phase[: 2 * size].view(2, count, width)
        torch.mm(q, vectors.T, out=angle)
        angle.mul_(2 * np.pi)
        torch.cos(angle, out=phase[0])
        torch.sin(angle, out=phase[1])
        return phase

    def fill(self, sl, matrix):
        count = len(matrix)
        table = self.table
        q, reduced = self.q[:count], self.reduced[:count]
        # Small host staging also handles read-only inputs and negative strides.
        q.copy_(torch.from_numpy(self.points[sl].copy(order="C")))
        torch.round(q, out=reduced)
        torch.sub(q, reduced, out=reduced)
        phase = self._phase(reduced, table.r)
        product = self.product[: 2 * count]
        # Stack both real products to read the signed coefficient table once
        # per GEMM. No full complex table, complex GEMM or host matrix stack.
        torch.mm(phase.view(2 * count, -1), table.b, out=product)
        torch.complex(product[:count], product[count:], out=matrix.view(count, -1))
        if table.atoms:
            # Only cell translations are periodic in q. Use original q here.
            phase = self._phase(q, table.frac)
            u = self.u[:count]
            torch.complex(phase[0], phase[1], out=u)
            h = matrix.view(count, table.atoms, 3, table.atoms, 3)
            h.mul_(u[:, None, None, :, None])
            u.imag.neg_()
            h.mul_(u[:, :, None, None, None])


def _device(device):
    if not torch.cuda.is_available() or torch.version.hip:
        reason = device_info()["reason"] or "Check PyTorch, the driver and CUDA visibility."
        raise Unavailable(f"NVIDIA CUDA unavailable. {reason} Run 'mosaic devices'.")
    count = torch.cuda.device_count()
    index = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
    if index >= count:
        raise Unavailable(f"{device} is outside the {count} visible CUDA device(s).")
    return torch.device("cuda", index)


class PreparedSpectrum:
    """Explicit CUDA session for one immutable IFC table and gauge.

    Upload on the first admitted call. Reuse the snapshot and solver handle
    until close(). Use serially, as a context manager. Each call returns
    synchronous host frequencies, so subsequent calls may use another stream.
    """

    def __init__(self, fc, *, device="cuda", gauge="cell", workspace_bytes=256 << 20, mode="gpu"):
        _options(device, None, workspace_bytes, "auto")
        if device in ("cpu", "auto") or mode not in ("gpu", "warp", "library"):
            raise ValueError("prepared evaluation requires an explicit CUDA device and GPU solver")
        if gauge not in ("cell", "position"):
            raise ValueError("gauge must be cell or position")
        self._fc = fc
        self._table = _Table(fc, gauge)
        self._factor = _factor(fc.crystal.masses)
        self._gauge = gauge
        self._request = device
        self._op = Spectrum(mode=mode, workspace_bytes=workspace_bytes)
        self.last = None

    def __enter__(self):
        if self._op.closed:
            raise RuntimeError("closed spectrum context")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._table = self._fc = None
        if self._op.solver is None:
            self._op.close()
        else:
            with torch.cuda.device(self._op.device):
                self._op.close()

    def _plan(self, count, batch):
        if self._op.closed:
            raise RuntimeError("closed spectrum context")
        self.last = None
        n = len(self._factor)
        if n > MAX_CUDA_ORDER:
            raise Unavailable(
                f"matrix order {n} exceeds CUDA limit {MAX_CUDA_ORDER}. Use device='cpu'."
            )
        if self._op.device.index is None:
            self._op.device = _device(self._request)
        if self._table is None:
            batch = min(batch, _host_batch(self._fc, n))
        with torch.cuda.device(self._op.device):
            return self._op._gpu(n, count, min(batch, count), self._table)

    def _compute(self, q, plan):
        points = q.reshape(-1, 3)
        with torch.cuda.device(self._op.device):
            fill = None
            if self._table is not None:
                if not self._table.resident:
                    self._table.upload(self._fc, self._op.device)
                fill = _Fourier(self._table, points, plan["batch"]).fill
            values = self._op._execute(
                plan,
                self._factor,
                lambda sl: self._fc.hessian(points[sl], gauge=self._gauge),
                fill=fill,
            )
        # The validated host result is private. Bound signed-root temporaries
        # independently of the total number of wave vectors.
        step = max(1, (4 << 20) // (8 * len(self._factor)))
        for first in range(0, len(values), step):
            part = values[first : first + step]
            part[:] = _signed(part)
        frequencies = values.reshape(*q.shape[:-1], -1)
        self.last = dict(
            self._op.last,
            fourier="cuda" if fill else "numpy",
            requested_device=self._request,
            selected_device=plan["device"],
            eigensolver=plan["engine"],
            fallback_reason=None,
        )
        return frequencies

    def frequencies(self, q, *, batch=8192):
        """Return signed THz at new fractional wave vectors, reusing this table."""
        self.last = None
        q = _points(q)
        try:
            plan = self._plan(q.size // 3, _positive(batch, "batch"))
        except Unavailable as exc:
            raise DeviceUnavailable(str(exc)) from exc
        return self._compute(q, plan)


def evaluate_cuda(fc, q, *, device, gauge, batch, workspace_bytes, fourier):
    """Only eligibility refusals may select CPU. Never retry execution."""
    auto = device == "auto"
    with PreparedSpectrum(
        fc, device="cuda" if auto else device, gauge=gauge, workspace_bytes=workspace_bytes
    ) as session:
        if fourier == "cpu":
            session._table = None
        if auto:
            session._op.mode = "auto"
        try:
            plan = session._plan(q.size // 3, batch)
        except (Unavailable, WorkspaceError) as exc:
            if auto:
                return None, str(exc)
            if isinstance(exc, WorkspaceError):
                raise
            raise DeviceUnavailable(str(exc)) from exc

        values = session._compute(q, plan)
        info = {
            key: session.last[key]
            for key in (
                "selected_device",
                "fourier",
                "eigensolver",
                "batch",
                "fallback_reason",
                "buffer_bytes",
                "device_scratch",
                "host_scratch",
            )
        }
        info["requested_device"] = device
        return FrequencyResult(values, info), None
