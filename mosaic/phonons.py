"""Device selection for saved force constants. Only the CUDA route imports torch."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

import numpy as np

from ._devices import MAX_CUDA_ORDER
from .ifc import IFCs, _points

# Conservative dispatch heuristics, in complex matrix entries per call.
_COLD_ELEMENTS = 128 * 1024**2
_WARM_ELEMENTS = 128 * 1024


class DeviceUnavailable(RuntimeError):
    """An explicit accelerator request could not be admitted."""


@dataclass(frozen=True, eq=False)
class FrequencyResult:
    """Signed THz in the input q shape, plus the actual execution choices."""

    frequencies: np.ndarray
    execution: dict


def _options(device, batch, workspace_bytes, fourier):
    if not isinstance(device, str) or not re.fullmatch(r"cpu|auto|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be cpu, auto, cuda or cuda:INDEX")
    for name, value in (("batch", batch), ("workspace_bytes", workspace_bytes)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if fourier not in ("auto", "cpu"):
        raise ValueError("fourier must be auto or cpu")


def _cpu_reason(n, count):
    if n > 96:
        return "automatic CUDA is qualified only through matrix order 96"
    # Do not pay for importing torch or starting CUDA on ordinary paths.
    # A live CUDA process can amortize those costs over many shorter requests.
    torch = sys.modules.get("torch")
    warm = torch is not None and torch.cuda.is_initialized()
    if count < 64 or count * n * n < (_WARM_ELEMENTS if warm else _COLD_ELEMENTS):
        return "small workload" if warm else "CUDA startup cost for this workload"
    return None


def _cpu_execution(device, batch, reason=None, *, fourier="numpy"):
    return {
        "requested_device": device,
        "selected_device": "cpu",
        "fourier": fourier,
        "eigensolver": "numpy",
        "batch": batch,
        "fallback_reason": reason,
    }


def evaluate(
    fc: IFCs, q, *, device="cpu", gauge="cell", batch=None, workspace_bytes=None, fourier="auto"
) -> FrequencyResult:
    """Evaluate arbitrary fractional q (..., 3) from a saved table.

    cpu is the NumPy default. auto may decline CUDA before execution. cuda
    and cuda:INDEX require a GPU solve. Set fourier="cpu" to supply host
    Hessians to the same solver. The CUDA workspace defaults to 256 MiB.
    """
    _options(device, batch, workspace_bytes, fourier)
    if gauge not in ("cell", "position"):
        raise ValueError("gauge must be cell or position")
    q = _points(q)
    count, n = q.size // 3, fc.B.shape[1]
    reason = _cpu_reason(n, count) if device == "auto" else None
    if device != "cpu" and reason is None:
        if n > MAX_CUDA_ORDER:
            raise DeviceUnavailable(
                f"matrix order {n} exceeds CUDA limit {MAX_CUDA_ORDER}. Use device='cpu'."
            )
        try:
            from .gpu._fourier import evaluate_cuda
        except ImportError as exc:
            reason = f"Install CUDA-enabled PyTorch to use CUDA ({exc})."
            if device != "auto":
                raise ImportError(reason) from exc
        else:
            result, reason = evaluate_cuda(
                fc,
                q,
                device=device,
                gauge=gauge,
                batch=batch or 8192,
                workspace_bytes=workspace_bytes or (256 << 20),
                fourier=fourier,
            )
            if result is not None:
                return result

    size = min(count, batch or 64)
    values = fc._numpy_frequencies(q, size, gauge)
    return FrequencyResult(values, _cpu_execution(device, size, reason))
