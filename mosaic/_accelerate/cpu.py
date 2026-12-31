"""Private interface to the optional, build-time CPU contractions."""

import ctypes
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import torch

_sizes = ContextVar("mosaic_cpu_team_sizes", default=None)


@contextmanager
def team_sizes():
    """Collect actual native team sizes for this build, including serial calls."""
    sizes = []
    token = _sizes.set(sizes)
    try:
        yield sizes
    finally:
        _sizes.reset(token)


class _Team(ctypes.Structure):
    _fields_ = [
        ("parallel", ctypes.c_void_p),
        ("threads", ctypes.c_int),
        ("used", ctypes.c_int),
    ]


@lru_cache(maxsize=1)
def _openmp():
    """Look up GNU OpenMP only in the dependencies already loaded by PyTorch."""
    try:
        path = torch._C.__file__
        if not path:
            return None
        runtime = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
        runtime.GOMP_parallel.restype = None
        runtime.omp_in_parallel.argtypes = []
        runtime.omp_get_max_threads.argtypes = []
    except (AttributeError, OSError):
        return None
    return runtime


def _team(limit):
    """Leave small calls, nested regions and non-GNU runtimes on the serial kernel.

    The work limits below allow a worker per 64 angular edge outputs, 256
    scatter entries, 16 image links or one polynomial site. The absolute
    bound matches the fixed-size task status array in the C dispatcher.
    """
    count = min(limit, torch.get_num_threads(), 64)
    if count < 2:
        return None
    runtime = _openmp()
    if runtime is None or runtime.omp_in_parallel():
        return None
    count = min(count, runtime.omp_get_max_threads())
    if count > 1:
        return _Team(ctypes.cast(runtime.GOMP_parallel, ctypes.c_void_p), count, 0)
    return None


def _run(kernel, limit, *args):
    team = _team(limit)
    status = kernel(*args, team)
    if (sizes := _sizes.get()) is not None:
        sizes.append(team.used if team is not None else 1)
    return status


@lru_cache(maxsize=1)
def library():
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("_kernels.so")))
        lib.mosaic_cpu_abi.argtypes = []
        lib.mosaic_cpu_abi.restype = ctypes.c_int
        if lib.mosaic_cpu_abi() != 2:
            return None
        for name, pointers, sizes in (
            ("mace_split", 9, 4),
            ("nequip_scatter", 6, 4),
            ("mace_links", 6, 7),
            ("mace_monomials", 7, 4),
            ("mace_lift", 7, 3),
        ):
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int64] * sizes
            if name != "mace_lift":
                fn.argtypes = [*fn.argtypes, ctypes.POINTER(_Team)]
            fn.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return lib


def _pointers(*arguments):
    """Check rank/shape in the caller. Require contiguous disjoint physical storage."""
    addresses, used = [], []
    for x, dtype, shape in arguments:
        if (
            type(x) is not torch.Tensor
            or x.device.type != "cpu"
            or x.dtype != dtype
            or x.layout != torch.strided
            or tuple(x.shape) != shape
            or not x.is_contiguous()
            or x.requires_grad
            or x.is_neg()
            or x.is_conj()
            or not x.numel()
        ):
            raise ValueError("expected detached contiguous CPU buffers of the specified layout")
        start = x.data_ptr()
        end = start + x.numel() * x.element_size()
        if (
            not start
            or start % 8
            or (x.storage_offset() + x.numel()) * x.element_size() > x.untyped_storage().nbytes()
            or any(start < hi and lo < end for lo, hi in used)
        ):
            raise ValueError("invalid or overlapping native buffers")
        used.append((start, end))
        addresses.append(start)
    return addresses


def split(plan, x, g, w, dw, maps, *, mixed):
    """Specialized 128-channel contraction. The outputs are private to this call."""
    c, u, v, p = plan.channels, plan.inputs, plan.outputs, len(plan.paths)
    e = len(x)
    if (
        type(mixed) is not bool
        or c != 128
        or not 1 <= u <= 4
        or not 1 <= v <= 64
        or not 1 <= p <= 32
        or not 1 <= e <= 4096
    ):
        raise ValueError("unsupported MACE split dimensions")
    d = torch.float64
    paths = torch.tensor(plan.paths, dtype=torch.long, device="cpu")
    inputs = _pointers(
        (x, d, (e, u * c)),
        (g, d, (e, v * c)),
        (w, d, (e, p * c)),
        (dw, d, (e, 3, p * c)),
        (maps, d, (e, 4, u, v)),
        (paths, torch.long, (p, 4)),
    )
    J = x.new_empty(e, 3, v * c)
    B = x.new_empty(e, 3, u * c) if mixed else None
    L = x.new_empty(e, 3, 3)
    error = _run(
        library().mace_split,
        min(e, e * v // 64),
        *inputs,
        J.data_ptr(),
        B.data_ptr() if mixed else None,
        L.data_ptr(),
        e,
        u,
        v,
        p,
    )
    if error:
        raise ArithmeticError(f"invalid MACE split layout or values ({error})")
    return J, B, L


def scatter(x, scalar, vector, src, dest, slots):
    """A new zeroed output includes all padded slots, including unused ones."""
    n, rows, _ = x.shape
    e, m = dest.shape
    if (
        type(slots) is not int
        or not 1 <= slots <= 65536
        or not 1 <= n * m <= 65536
        or not 1 <= e * m <= 1048576
        or e > 65536
        or rows != 3 * m
    ):
        raise ValueError("unsupported NequIP scatter dimensions")
    d = torch.float64
    args = _pointers(
        (x, d, (n, rows, 320)),
        (scalar, d, (e, 128)),
        (vector, d, (e, 3, 64)),
        (src, torch.long, (e,)),
        (dest, torch.long, (e, m)),
    )
    out = x.new_zeros(slots, 3, 192)
    error = _run(
        library().nequip_scatter, min(slots, e * m // 256), *args, out.data_ptr(), n, e, m, slots
    )
    if error:
        raise ArithmeticError(f"invalid NequIP scatter addresses or values ({error})")
    return out


def links(plan, x, kernel, weights, index, msg):
    """Add representative incoming links to a private message buffer."""
    e, u, v = kernel.shape
    n, p, t = len(index), len(plan.paths), len(msg)
    m = len(x)
    if (
        not 1 <= e <= 4096
        or not 1 <= m <= 65536
        or not 1 <= t <= 2048
        or not 1 <= n <= 1048576
        or plan.channels != 128
        or plan.inputs != u
        or plan.outputs != v
    ):
        raise ValueError("unsupported MACE link dimensions")
    paths = torch.tensor(plan.paths, dtype=torch.long, device="cpu")
    d = torch.float64
    args = _pointers(
        (x, d, (m, 3, u, 128)),
        (kernel, d, (e, u, v)),
        (weights, d, (e, p * 128)),
        (index, torch.long, (n, 3)),
        (paths, torch.long, (p, 4)),
        (msg, d, (t, 3, v * 128)),
    )
    error = _run(library().mace_links, min(t, n // 16), *args, e, u, v, p, n, m, t)
    if error:
        raise ArithmeticError(f"invalid MACE link addresses or values ({error})")


def monomials(x, weights, rules, species, outputs):
    """Return the value, Jacobian and half-Hessian in Factored's layout."""
    n, t, k = len(x), len(rules), len(weights)
    if (
        type(outputs) is not int
        or not 1 <= outputs <= 16
        or not 1 <= n <= 128
        or not 1 <= k <= 128
        or not 1 <= t <= 65536
        or n * outputs > 256
    ):
        raise ValueError("unsupported MACE monomial dimensions")
    d = torch.float64
    args = _pointers(
        (x, d, (n, 16, 128)),
        (weights, d, (k, t, 128)),
        (rules, torch.long, (t, 4)),
        (species, torch.long, (n,)),
    )
    v = x.new_zeros(n, outputs, 128)
    J = x.new_zeros(n, outputs, 16, 128)
    H = x.new_zeros(n, outputs, 16, 16, 128)
    error = _run(
        library().mace_monomials,
        n,
        *args,
        v.data_ptr(),
        J.data_ptr(),
        H.data_ptr(),
        n,
        outputs,
        t,
        k,
    )
    if error:
        raise ArithmeticError(f"invalid MACE monomial plan or values ({error})")
    return (
        v.transpose(1, 2).reshape(n * 128, outputs, 1),
        J.permute(0, 3, 1, 2).reshape(n * 128, outputs, 16),
        H.permute(0, 4, 1, 2, 3).reshape(n * 128, outputs * 16, 16),
    )


def lift(grid, dims, pi, shift, W, sign):
    """One bounded level of the signed block lift."""
    ops, n = pi.shape
    length = len(grid)
    if not 1 <= length <= 500000 or not 1 <= n <= 8 or not 1 <= ops <= 8:
        raise ValueError("unsupported signed lift dimensions")
    base = grid.clone()
    d, i = torch.float64, torch.long
    args = _pointers(
        (base, d, (length, 9)),
        (dims, i, (3,)),
        (pi, i, (ops, n)),
        (shift, i, (ops, n, 3)),
        (W, i, (ops, 3, 3)),
        (sign, d, (ops, 3)),
        (grid, d, (length, 9)),
    )
    error = library().mace_lift(*args, n, length, ops)
    if error:
        raise ArithmeticError(f"invalid MACE image transformation ({error})")
