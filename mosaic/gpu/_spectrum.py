"""Memory-bounded, checked complex FP64 eigenvalues on arbitrary wave vectors."""

import numpy as np
import torch

from mosaic._devices import MAX_CUDA_ORDER
from mosaic.ifc import THZ, _hermitian, _points, _real, _signed

from ._cusolver import Solver
from ._plan import MIB, available
from ._runtime import Unavailable, current, module


class WorkspaceError(MemoryError):
    """Explicit buffers could not be admitted before starting the calculation."""


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _factor(masses):
    m = _real(masses, "masses")
    if m.ndim != 1 or not len(m) or np.any(m <= 0):
        raise ValueError("masses must be a nonempty positive vector")
    return THZ / np.repeat(np.sqrt(m), 3)


def _checked(w):
    """Check the private output and stably order only rows with roundoff inversions."""
    if not np.isfinite(w).all():
        raise ArithmeticError("nonfinite eigenvalues")
    for i in np.flatnonzero((w[:, 1:] < w[:, :-1]).any(axis=1)):
        row = w[i]
        # Compare with the running peak so many tiny drops cannot hide a
        # large reversal. A distant, much larger mode must not set the scale.
        peak = np.maximum.accumulate(row)
        tolerance = 8 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(peak))
        with np.errstate(over="ignore"):  # Opposite finite extremes give an infinite gap.
            if np.any(peak - row > tolerance):
                raise ArithmeticError(f"unsorted eigenvalues in row {i}")
        row.sort(kind="stable")
    return w


def _host_batch(fc, n):
    return max(1, (64 * MIB) // (32 * len(fc.R) + 48 * n * n + 16 * n))


def _cpu(h, factor):
    return np.linalg.eigvalsh(_hermitian(h * factor[:, None] * factor[None, :]))


def _bytes(n, batch, lib, scratch):
    # Conservative 512-byte rounding of each explicit CUDA allocation.
    arrays = [16 * n * n * batch, 8 * n * batch, 8 * n, 4]
    if lib:
        arrays.extend((4 * batch, scratch))
    return sum((a + 511) // 512 * 512 for a in arrays)


class Spectrum:
    """One stream at a time. Use as a context manager to release cuSOLVER.

    auto selects between NumPy and the two accelerated solvers. gpu requires a
    GPU path. warp and library force a solver for testing. All modes consume
    host matrices in the same units as IFCs.hessian. Workspace limits apply to
    explicit device buffers, excluding driver and library context overheads.
    """

    def __init__(self, *, mode="auto", device="cuda", workspace_bytes=256 * MIB):
        if mode not in ("auto", "gpu", "warp", "library", "numpy"):
            raise ValueError("unknown spectrum mode")
        self.mode = mode
        self.device = torch.device(device)
        self.budget = _positive(workspace_bytes, "workspace_bytes")
        self.solver = None
        self.last = None
        self.closed = False

    def __enter__(self):
        if self.closed:
            raise RuntimeError("closed spectrum context")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.closed = True
        if self.solver is not None:
            self.solver.close()
            self.solver = None

    def _gpu(self, n, count, batch, table=None):
        lib = self.mode == "library" or (self.mode != "warp" and n > 32)
        if n > MAX_CUDA_ORDER or (not lib and n > 32):
            raise Unavailable("matrix order exceeds solver limit")
        device = current(self.device)
        if self.mode == "auto" and (
            n > 96
            or torch.cuda.get_device_capability(device) != (12, 0)
            or torch.version.cuda != "12.8"
            or torch.__version__.split("+")[0] != "2.10.0"
        ):
            raise Unavailable("unqualified automatic spectrum configuration")
        if self.solver is not None and device != self.solver.device:
            raise Unavailable("one device per solver context")
        if table is not None and table.buffer_bytes(1) + _bytes(n, 1, lib, 0) > self.budget:
            raise WorkspaceError(
                f"CUDA Fourier table and one solve exceed {self.budget} bytes. "
                "Increase workspace_bytes or use fourier='cpu'."
            )
        module("spectrum.cu")
        if lib and self.solver is None:
            self.solver = Solver(device)
        # available() already excludes resident allocations. The user budget
        # includes the table even when retained across requests.
        resident = table.resident if table is not None else 0
        limit = min(available(device) + resident, self.budget)
        size = min(batch, (2**31 - 256) // (n * n), 2**19)
        # Plan before upload. Reserve the maximum of full and tail workspaces.
        while size:
            extra = table.buffer_bytes(size) if table is not None else 0
            if _bytes(n, size, lib, 0) + extra <= limit:
                chunks = {size, count % size} - {0}
                if lib:
                    costs = [self.solver.query(k, n) for k in chunks]
                    gpu = max(x for x, _ in costs)
                    cpu = max(y for _, y in costs)
                else:
                    gpu = cpu = 0
                predicted = _bytes(n, size, lib, gpu) + extra
                if predicted <= limit and cpu <= 128 * MIB:
                    return {
                        "engine": "cusolver" if lib else "warp",
                        "batch": size,
                        "count": count,
                        "width": n,
                        "device": str(device),
                        "device_scratch": gpu,
                        "host_scratch": cpu,
                        "buffer_bytes": predicted,
                        "budget_bytes": limit,
                    }
            size //= 2
        raise WorkspaceError(
            f"no CUDA batch fits for order {n} under {limit} bytes. "
            "Increase workspace_bytes, use CPU Fourier assembly or select cpu."
        )

    def _choose(self, n, count, batch):
        if self.closed:
            raise RuntimeError("closed spectrum context")
        self.last = None
        reason = None
        if self.mode == "numpy":
            reason = "explicit CPU"
        elif self.mode == "auto" and count * n * n < 4096:
            reason = "small host workload"
        else:
            try:
                return self._gpu(n, count, batch)
            except (Unavailable, WorkspaceError) as exc:
                if self.mode != "auto":
                    raise
                reason = str(exc)
        return {
            "engine": "numpy",
            "fallback": reason,
            "batch": min(batch, 64),
            "count": count,
            "width": n,
            "buffer_bytes": 0,
            "device_scratch": 0,
            "host_scratch": 0,
        }

    def _run(self, factor, count, batch, source):
        n = len(factor)
        plan = self._choose(n, count, min(_positive(batch, "batch"), count))
        return self._execute(plan, factor, source)

    def _execute(self, plan, factor, source, *, fill=None):
        """Solve checked private matrices, supplied on the host or filled in place."""
        n, count = plan["width"], plan["count"]
        engine, b = plan["engine"], plan["batch"]
        result = np.empty((count, n), dtype=np.float64)
        if engine != "numpy":
            dev = plan["device"]
            kernel = module("spectrum.cu")
            scale = torch.as_tensor(factor, device=dev)
            bad = torch.empty(1, dtype=torch.int32, device=dev)
            matrix = torch.empty((b, n, n), dtype=torch.complex128, device=dev)
            values = torch.empty((b, n), dtype=torch.float64, device=dev)
            if engine == "cusolver":
                flags = torch.empty(b, dtype=torch.int32, device=dev)
                gpu = torch.empty(plan["device_scratch"], dtype=torch.uint8, device=dev)
                host = torch.empty(plan["host_scratch"], dtype=torch.uint8, device="cpu")
        for first in range(0, count, b):
            size = min(b, count - first)
            sl = slice(first, first + size)
            if engine == "numpy":
                result[sl] = _cpu(source(sl), factor)
                continue
            a, w = matrix[:size], values[:size]
            if fill is None:
                # Factorization is destructive only on this private copy.
                h = source(sl)
                if not h.flags.c_contiguous or not h.flags.writeable:
                    h = h.copy(order="C")
                a.copy_(torch.from_numpy(h))
                del h
            else:
                fill(sl, a)
            bad.zero_()
            kernel.launch(
                "scalecheck",
                ((a.numel() + 255) // 256, 1, 1),
                (256, 1, 1),
                a,
                scale,
                bad,
                n,
                a.numel(),
            )
            if bad.item():
                raise ValueError("nonfinite or non-Hermitian dynamical matrix")
            if engine == "warp":
                kernel.launch("small_spectrum", (size, 1, 1), (32, 1, 1), a, w, n)
            else:
                self.solver.solve(a, w, gpu, host, flags)
            torch.from_numpy(result[sl]).copy_(w)
        result = _checked(result)
        self.last = dict(plan, calls=(count + b - 1) // b)
        return result

    def values(self, h, masses, *, batch=2**19):
        """Return all ordered squared frequencies (THz²) for a host stack.

        A solver value may fall below its row's running maximum p by at most
        8 * eps64 * max(1, abs(p)) in THz². Such rows are stably sorted,
        preserving individual values and signs. Larger drops raise ArithmeticError.
        """
        factor = _factor(masses)
        h = np.asarray(h)
        if (
            h.ndim != 3
            or h.dtype != np.complex128
            or h.shape[1:] != (len(factor), len(factor))
            or len(h) == 0
        ):
            raise ValueError("expected a nonempty stack of complex FP64 Hessians")
        return self._run(factor, len(h), batch, lambda sl: h[sl])

    def frequencies(self, fc, q, *, gauge="cell", batch=8192):
        """Signed THz with the public Fourier transform and arbitrary q shape."""
        q = _points(q)
        points = q.reshape(-1, 3)
        if gauge not in ("cell", "position"):
            raise ValueError("gauge must be cell or position")
        factor = _factor(fc.crystal.masses)
        n = len(factor)
        # Limit transient host phase and matrix batches as well. Output and
        # the original table are host-resident and are outside this allowance.
        host = _host_batch(fc, n)
        count = len(points)
        vals = self._run(
            factor,
            count,
            min(_positive(batch, "batch"), host),
            lambda sl: fc.hessian(points[sl], gauge=gauge),
        )
        return _signed(vals).reshape(*q.shape[:-1], n)


def frequencies(fc, q, *, gauge="cell", batch=8192, **options):
    """One-shot signed frequency consumer. Reuse Spectrum for repeated calls."""
    with Spectrum(**options) as op:
        return op.frequencies(fc, q, gauge=gauge, batch=batch)
