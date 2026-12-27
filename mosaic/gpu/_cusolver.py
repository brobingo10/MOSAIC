"""Narrow cuSOLVER XsyevBatched binding derived from perf04/eigen.

Only eigenvalues are requested. The matrix pointer must be a private,
previously checked CUDA copy, overwritten by the library. Work sizes are
queried before allocating any batch. No cuSOLVER pointers escape this file.
"""

import ctypes as ct

import numpy as np
import torch

from ._runtime import Unavailable, _check, library


class Solver:
    def __init__(self, device):
        self.device = device
        lib = library(
            "cusolver", "cuSOLVER", ("libcusolver.so.11", "libcusolver.so.12", "libcusolver.so")
        )
        ptr, sz, i64, i32 = ct.c_void_p, ct.c_size_t, ct.c_int64, ct.c_int

        def bind(name, *signature):
            try:
                fn = getattr(lib, "cusolverDn" + name)
            except AttributeError as exc:
                raise Unavailable("cuSOLVER XsyevBatched API required") from exc
            fn.argtypes = signature
            fn.restype = i32
            return fn

        self.handle, self.params = ptr(), ptr()
        self.destroy = bind("Destroy", ptr)
        self.release = bind("DestroyParams", ptr)
        self.setstream = bind("SetStream", ptr, ptr)
        args = [ptr, ptr, i32, i32, i64, i32, ptr, i64, i32, ptr, i32]
        self.sizes = bind("XsyevBatched_bufferSize", *args, ct.POINTER(sz), ct.POINTER(sz), i64)
        self.eig = bind("XsyevBatched", *args, ptr, sz, ptr, sz, ptr, i64)
        create = bind("Create", ct.POINTER(ptr))
        params = bind("CreateParams", ct.POINTER(ptr))
        _check(create, ct.byref(self.handle))
        try:
            _check(params, ct.byref(self.params))
        except BaseException:
            _check(self.destroy, self.handle)
            raise

    def close(self):
        if self.handle is not None:
            handle, params = self.handle, self.params
            self.params = self.handle = None
            try:
                _check(self.release, params)
            finally:
                _check(self.destroy, handle)

    def _args(self, size, n, a=None, w=None):
        if (
            self.handle is None
            or torch.cuda.current_device() != self.device.index
            or not 1 <= n <= 256
            or size < 1
            or size * n * n >= 2**31
        ):
            raise ValueError("invalid cuSOLVER device, lifetime or dimensions")
        _check(self.setstream, self.handle, torch.cuda.current_stream().cuda_stream)
        # CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, CUDA_C_64F, CUDA_R_64F
        return self.handle, self.params, 0, 0, n, 5, a, n, 1, w, 5

    def query(self, size, n):
        d, h = ct.c_size_t(), ct.c_size_t()
        _check(self.sizes, *self._args(size, n), ct.byref(d), ct.byref(h), size)
        return d.value, h.value

    def solve(self, a, w, dev, host, flags):
        size, n, _ = a.shape
        # The row-major Hermitian array represents A.T in column-major
        # order. A.T and A have the same spectrum. This saves one matrix.
        args = self._args(size, n, a.data_ptr(), w.data_ptr())
        _check(
            self.eig,
            *args,
            dev.data_ptr(),
            dev.numel(),
            host.data_ptr(),
            host.numel(),
            flags.data_ptr(),
            size,
        )
        # Blocking transfer keeps the host workspace alive until completion.
        info = flags[:size].cpu().numpy()
        if info.any():
            raise ArithmeticError(f"cuSOLVER XsyevBatched status {np.unique(info)}")
