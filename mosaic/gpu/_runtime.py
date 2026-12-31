"""Optional CUDA driver launches. No build toolchain or process-wide patches.

Compiled once per active context from the source shipped with this package.
Like ATen operations, each launch uses the caller's PyTorch CUDA stream.
The owning adapter creates all pointer arguments. No user-defined code is
accepted. Derived from perf04/cuda.py.
"""

import ctypes as ct
import os
from functools import cache, lru_cache
from itertools import pairwise
from pathlib import Path
from threading import RLock

import torch

from mosaic._devices import MIN_CUDA_MAJOR

_INT, _PTR, _STR, _SIZE = ct.c_int, ct.c_void_p, ct.c_char_p, ct.c_size_t
_LOCK = RLock()
_MAX = 2**31 - 1


class Unavailable(Exception):
    """An optional accelerator is ineligible *before* the derivative starts."""


def library(package, name, sonames):
    """Find PyTorch's CUDA wheels first. The system loader is a fallback."""
    base = Path(torch.__file__).resolve().parents[1] / "nvidia" / package / "lib"
    for path in [*(base / s for s in sonames), *sonames]:
        try:
            return ct.CDLL(str(path))
        except OSError:
            continue
    raise Unavailable(f"missing {name} library")


def _check(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned {status}")


def current(device):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.hip:
        raise Unavailable("NVIDIA CUDA device required")
    active = torch.cuda.current_device()
    if device.index is not None and device.index != active:
        raise Unavailable("select the model's CUDA device first")
    if (
        torch.cuda.get_device_capability()[0] < MIN_CUDA_MAJOR
        or torch.cuda.is_current_stream_capturing()
    ):
        raise Unavailable("FP64 atomics and ordinary eager execution required")
    return torch.device("cuda", active)


def tensors(device, *groups):
    """Validate physical flat buffers, including storage offsets and aliasing."""
    ranges = []
    for dtype, values in groups:
        for value in values:
            if (
                value.layout != torch.strided
                or value.dtype != dtype
                or value.device != device
                or not value.is_cuda
                or not value.is_contiguous()
                or value.requires_grad
                or value.is_conj()
                or value.is_neg()
                or value.numel() == 0
            ):
                raise ValueError("expected a nonempty detached physical CUDA tensor")
            start = value.data_ptr()
            ranges.append((start, start + value.numel() * value.element_size()))
    ranges.sort()
    if any(x[1] > y[0] for x, y in pairwise(ranges)):
        raise ValueError("overlapping CUDA buffers")


@lru_cache(maxsize=1)
def _driver():
    return library("", "CUDA driver", ("libcuda.so.1",))


def _context():
    driver = _driver()
    ctx = _PTR()
    _check(driver.cuCtxGetCurrent, ct.byref(ctx))
    if not ctx.value:
        # Activate the primary context for a fresh process without a tensor.
        torch.empty(0, device="cuda")
        _check(driver.cuCtxGetCurrent, ct.byref(ctx))
    if not ctx.value:
        raise Unavailable("no CUDA context")
    return ctx.value


class _Module:
    def __init__(self, file, context):
        self.device = torch.cuda.current_device()
        self.context = context
        self.driver = _driver()
        nv = library(
            "cuda_nvrtc",
            "NVRTC",
            ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"),
        )
        program = _PTR()
        src = Path(__file__).with_name(file)
        _check(
            nv.nvrtcCreateProgram,
            ct.byref(program),
            _STR(src.read_bytes()),
            _STR(file.encode()),
            0,
            None,
            None,
        )
        major, minor = torch.cuda.get_device_capability()
        options = (_STR * 2)(f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17")
        try:
            size = _SIZE()
            if nv.nvrtcCompileProgram(program, len(options), options):
                _check(nv.nvrtcGetProgramLogSize, program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                _check(nv.nvrtcGetProgramLog, program, log)
                raise Unavailable(f"cannot compile {file}: {log.value.decode()}")
            _check(nv.nvrtcGetCUBINSize, program, ct.byref(size))
            binary = ct.create_string_buffer(size.value)
            _check(nv.nvrtcGetCUBIN, program, binary)
            self.handle = _PTR()
            _check(self.driver.cuModuleLoadData, ct.byref(self.handle), binary)
        finally:
            _check(nv.nvrtcDestroyProgram, ct.byref(program))
        self.symbols = {}

    def launch(self, name, blocks, threads, *args):
        if (
            self.device != torch.cuda.current_device()
            or _context() != self.context
            or not 1 <= blocks[0] <= _MAX
            or any(not 1 <= n <= 65535 for n in blocks[1:])
        ):
            raise ValueError("wrong CUDA context or invalid grid")
        if name not in self.symbols:
            fn = _PTR()
            _check(self.driver.cuModuleGetFunction, ct.byref(fn), self.handle, _STR(name.encode()))
            self.symbols[name] = fn
        values = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if arg.device.type != "cuda" or arg.device.index != self.device:
                    raise ValueError("off-device CUDA argument")
                values.append(_PTR(arg.data_ptr()))
            elif isinstance(arg, float):
                values.append(ct.c_double(arg))
            else:
                if not -_MAX <= int(arg) <= _MAX:
                    raise OverflowError("kernel integer overflow")
                values.append(_INT(int(arg)))
        ptrs = (_PTR * len(args))(*(ct.addressof(v) for v in values))
        stream = _PTR(torch.cuda.current_stream().cuda_stream)
        _check(
            self.driver.cuLaunchKernel,
            self.symbols[name],
            *map(int, blocks),
            *map(int, threads),
            0,
            stream,
            ptrs,
            None,
        )


@cache
def _module(pid, context, name):
    # CUDA primary context owns the module until context destruction.
    return _Module(name, context)


def module(name):
    with _LOCK:
        return _module(os.getpid(), _context(), name)
