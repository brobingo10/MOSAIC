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

# Required launch widths, including the 32 x 3 mixed-product block.
_IFC_KERNELS = {
    "images.cu": {
        "transport": 128,
        "scalar_image": 192,
        "mixed": 96,
        "scatter": 128,
        "active_slabs": 256,
        "polarize": 256,
    },
    "gate.cu": {"density_gate": 384},
    "polynomial.cu": {"reduce_monomials": 128},
}


class Unavailable(Exception):
    """An optional accelerator is ineligible *before* the derivative starts."""


def library(package, name, sonames):
    """Find PyTorch's CUDA wheels first. The system loader is a fallback."""
    base = Path(torch.__file__).resolve().parents[1] / "nvidia"
    folders = [base / package / "lib"]
    if package == "cuda_nvrtc" and torch.version.cuda:
        # CUDA 13 wheels use nvidia/cu13/lib. Prefer the matching soname
        # when multiple toolkit generations are on the loader path.
        major = torch.version.cuda.split(".")[0]
        folders.insert(0, base / f"cu{major}" / "lib")
        sonames = sorted(sonames, key=lambda s: s != f"libnvrtc.so.{major}")
    for path in [*(folder / s for s in sonames for folder in folders), *sonames]:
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
    if torch.cuda.get_device_capability()[0] < MIN_CUDA_MAJOR:
        raise Unavailable("FP64 atomicAdd requires compute capability 6.0 or newer")
    if torch.cuda.is_current_stream_capturing():
        raise Unavailable("CUDA stream capture is incompatible with eager execution")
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


def _target(nv, driver, major, minor):
    """Check the actual compiler and driver, independently of PyTorch's build."""
    target = 10 * major + minor
    api, a, b, count = _INT(), _INT(), _INT(), _INT()
    _check(driver.cuDriverGetVersion, ct.byref(api))
    try:
        _check(nv.nvrtcVersion, ct.byref(a), ct.byref(b))
        _check(nv.nvrtcGetNumSupportedArchs, ct.byref(count))
        arches = (_INT * count.value)()
        _check(nv.nvrtcGetSupportedArchs, arches)
        if not all(hasattr(nv, fn) for fn in ("nvrtcGetCUBINSize", "nvrtcGetCUBIN")):
            raise Unavailable("NVRTC lacks CUBIN generation")
    except AttributeError as exc:
        raise Unavailable("NVRTC lacks architecture discovery") from exc
    version = f"{a.value}.{b.value}"
    if target not in arches:
        raise Unavailable(f"NVRTC {version} cannot target sm_{target}")
    # Some CUDA 13 wheels ship NVRTC without an $ORIGIN runpath. Load
    # only its matching sibling, never a file relative to the caller's cwd.
    compiler = Path(nv._name)
    if a.value >= 13 and compiler.is_absolute():
        builtins = compiler.with_name(f"libnvrtc-builtins.so.{version}")
        if builtins.is_file():
            try:
                nv.builtins = ct.CDLL(str(builtins))
            except OSError as exc:
                raise Unavailable(f"cannot load NVRTC {version} builtins: {exc}") from exc
    return {
        "compute_capability": [major, minor],
        "target": f"sm_{target}",
        "driver_api": api.value,
        "nvrtc": version,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
    }


def _load_cubin(driver, handle, binary, target):
    status = driver.cuModuleLoadData(ct.byref(handle), binary)
    # Only classify incompatibility of this CUBIN as a preflight rejection.
    # Never recover OOM, context errors or asynchronous execution failures.
    if status in (200, 209):  # CUDA_ERROR_INVALID_IMAGE, CUDA_ERROR_NO_BINARY_FOR_GPU
        raise Unavailable(f"CUDA driver rejected {target} CUBIN (error {status})")
    if status:
        raise RuntimeError(f"cuModuleLoadData returned {status}")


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
        major, minor = torch.cuda.get_device_capability()
        target = f"sm_{major}{minor}"
        if file in _IFC_KERNELS:
            self.runtime = _target(nv, self.driver, major, minor)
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
        options = (_STR * 2)(f"--gpu-architecture={target}".encode(), b"--std=c++17")
        try:
            size = _SIZE()
            status = nv.nvrtcCompileProgram(program, len(options), options)
            if status == 1 and file in _IFC_KERNELS:  # NVRTC_ERROR_OUT_OF_MEMORY
                raise MemoryError(f"NVRTC ran out of memory compiling {file} for {target}")
            if status:
                _check(nv.nvrtcGetProgramLogSize, program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                _check(nv.nvrtcGetProgramLog, program, log)
                detail = log.value.decode(errors="replace").strip() or f"NVRTC error {status}"
                raise Unavailable(f"cannot compile {file} for {target}: {detail}")
            _check(nv.nvrtcGetCUBINSize, program, ct.byref(size))
            if not size.value:
                raise Unavailable(f"NVRTC produced no CUBIN for {target}")
            binary = ct.create_string_buffer(size.value)
            _check(nv.nvrtcGetCUBIN, program, binary)
            self.handle = _PTR()
            if file in _IFC_KERNELS:
                _load_cubin(self.driver, self.handle, binary, target)
            else:
                _check(self.driver.cuModuleLoadData, ct.byref(self.handle), binary)
        finally:
            _check(nv.nvrtcDestroyProgram, ct.byref(program))
        self.symbols = {}
        try:
            for name, width in _IFC_KERNELS.get(file, {}).items():
                # CUDA's lazy loader may defer kernel validation until lookup.
                fn = self._symbol(name, preflight=True)
                limit = _INT()
                # CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0.
                _check(self.driver.cuFuncGetAttribute, ct.byref(limit), 0, fn)
                if limit.value < width:
                    raise Unavailable(f"{name} requires {width} threads per block")
        except Exception:
            _check(self.driver.cuModuleUnload, self.handle)
            raise

    def _symbol(self, name, *, preflight=False):
        if name not in self.symbols:
            fn = _PTR()
            status = self.driver.cuModuleGetFunction(ct.byref(fn), self.handle, _STR(name.encode()))
            if preflight and status in (200, 209, 500):  # invalid image, no binary, not found
                raise Unavailable(f"CUDA driver cannot load kernel {name} (error {status})")
            if status:
                raise RuntimeError(f"cuModuleGetFunction returned {status}")
            self.symbols[name] = fn
        return self.symbols[name]

    def launch(self, name, blocks, threads, *args):
        if (
            self.device != torch.cuda.current_device()
            or _context() != self.context
            or not 1 <= blocks[0] <= _MAX
            or any(not 1 <= n <= 65535 for n in blocks[1:])
        ):
            raise ValueError("wrong CUDA context or invalid grid")
        fn = self._symbol(name)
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
            fn,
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
