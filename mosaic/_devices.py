"""Discover devices in the interpreter that will actually run the calculation."""

import os
import sys
import warnings

# The FP64 spectrum solvers work on a 3N x 3N dynamical matrix.
MAX_CUDA_ORDER = 256
MIN_CUDA_MAJOR = 6


class ModelDeviceUnavailable(ValueError):
    """An explicitly requested model device is unavailable before construction."""


def check_model_device(torch, requested):
    """Check the picker's devices and bind bare CUDA to the current logical index."""
    name = str(requested)
    prefix, sep, suffix = name.partition(":")
    if prefix != "cuda" or (sep and not (suffix.isascii() and suffix.isdecimal())):
        raise ValueError("use cuda or cuda:INDEX for a CUDA device")
    info = device_info()
    visible = [row["device"] for row in info["cuda"]]
    detail = info["reason"] or ""
    if visible:
        # Compare before torch.device can narrow a large index, such as 256.
        # Bare "cuda" always means the current device, even if another works.
        target = name if sep else f"cuda:{torch.cuda.current_device()}"
        if target in visible and torch.device(requested).index == (int(suffix) if sep else None):
            # An unindexed torch.device follows later changes of the caller's
            # current device. The model and all of its tensor buffers do not.
            return target
        detail = f"Visible CUDA devices: {', '.join(visible)}. {detail}".strip()
    raise ModelDeviceUnavailable(
        f"CUDA device {name} is unavailable. {detail} "
        "Use device='cpu' (CLI --device cpu) or run 'mosaic devices'."
    )


def _supports(architectures, major, minor):
    """Reject known mismatches without launching a kernel on each card.

    CUDA cubins work within one major version, PTX can target a newer GPU.
    Leave unknown or architecture-specific formats to the runtime.
    """
    target = 10 * major + minor
    for arch in architectures:
        kind, _, number = arch.partition("_")
        if kind not in ("sm", "compute") or not number.isdecimal():
            return True
        code = int(number)
        if code <= target and (kind == "compute" or code // 10 == major):
            return True
    return not architectures


def device_info():
    """Return a JSON-ready inventory of CPU and usable logical CUDA devices.

    This is an explicit, lazy probe. It imports optional PyTorch and queries the
    CUDA runtime, without opening a model, allocating tensors or changing devices.
    Never infer indices from a system GPU list or the visibility mask. A job may
    see a subset of the hardware in a different order.
    """
    info = {
        "python": sys.executable,
        "torch_version": None,
        "cuda_version": None,
        "default": "cpu",
        "cuda": [],
    }

    def finish(status, reason=None):
        return dict(info, status=status, reason=reason)

    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return finish("missing_torch", "PyTorch is not installed in this environment.")
        return finish("error", f"PyTorch could not load ({exc}).")
    except Exception as exc:  # noqa: BLE001 - a broken optional runtime must not disable CPU
        return finish("error", f"PyTorch could not load ({exc}).")

    try:
        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = torch.version.cuda
        if getattr(torch.version, "hip", None):
            return finish("rocm", "This PyTorch build uses ROCm. NVIDIA CUDA is unavailable.")
        if not info["cuda_version"]:
            mps = getattr(getattr(torch, "backends", None), "mps", None)
            if getattr(torch.version, "xpu", None) or (mps is not None and mps.is_built()):
                return finish("non_cuda", "MOSAIC GPU calculations require NVIDIA CUDA.")
            return finish(
                "cpu_only",
                "This environment has CPU-only PyTorch. For an NVIDIA GPU, use CUDA-enabled PyTorch.",
            )
        if os.environ.get("CUDA_VISIBLE_DEVICES", "all").strip() in ("", "-1"):
            return finish("hidden", "CUDA_VISIBLE_DEVICES hides all GPUs in this environment.")
        with warnings.catch_warnings(record=True) as messages:
            if not torch.cuda.is_available():
                detail = (
                    str(messages[-1].message) if messages else "Check the driver and visibility."
                )
                return finish("unavailable", f"PyTorch cannot access a CUDA GPU. {detail}")
            count = torch.cuda.device_count()
            if count == 0:
                return finish("unavailable", "PyTorch sees no CUDA devices.")
            failures = []
            architectures = torch.cuda.get_arch_list()
            incompatible = 0
            for index in range(count):
                device = f"cuda:{index}"
                try:
                    props = torch.cuda.get_device_properties(index)
                    if not _supports(architectures, props.major, props.minor):
                        incompatible += 1
                        failures.append(
                            f"{device} ({props.name}, sm_{props.major}{props.minor}) needs "
                            "a compatible PyTorch CUDA build."
                        )
                        continue
                    info["cuda"].append(
                        {
                            "device": device,
                            "name": props.name,
                            "capability": [props.major, props.minor],
                            "max_phonon_atoms": MAX_CUDA_ORDER // 3
                            if props.major >= MIN_CUDA_MAJOR
                            else 0,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - isolate failures to one GPU
                    failures.append(f"Cannot query {device} ({exc}).")
        if not info["cuda"]:
            status = "incompatible" if incompatible == count else "error"
            return finish(status, " ".join(failures))
        # Honor an existing device selection in a long-lived Python session.
        info["default"] = info["cuda"][0]["device"]
        if torch.cuda.is_initialized():
            current = f"cuda:{torch.cuda.current_device()}"
            if any(row["device"] == current for row in info["cuda"]):
                info["default"] = current
        return finish("available", " ".join(failures) or None)
    except Exception as exc:  # noqa: BLE001 - report initialization errors to all interfaces
        info.update(default="cpu", cuda=[])
        return finish("error", f"CUDA discovery failed ({exc}).")
