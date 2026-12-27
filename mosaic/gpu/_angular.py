"""Native uvu impulse probes (Worker 11) and streamed, weighted scatter.

Sender irrep copies do not mix in a weighted uvu path. Input copy c probes
row batch*copies+c. Never reorder the weight offsets when sorting by output.
The full tensor product remains the authority for the angular coefficients.
"""

import numpy as np
import torch

from mosaic._accelerate import Unsupported
from mosaic._accelerate.angular import Path, path_layout

from ._runtime import Unavailable, current, module, tensors


def layout(tp):
    try:
        paths = path_layout(tp)
    except Unsupported as exc:
        raise Unavailable(str(exc)) from exc
    if max(tp.irreps_in1.dim, tp.irreps_out.dim, tp.weight_numel) >= 2**30:
        raise Unavailable("unsupported tensor product dimensions")
    return tuple(paths)


class AngularPlan:
    """Immutable host routing for one model layer. Never cache a structure's basis."""

    def __init__(self, tp, *, specialize=True):
        self.tp = tp
        self.paths = paths = layout(tp)
        self.fin = tp.irreps_in1.dim
        self.fout = tp.irreps_out.dim
        self.nw = tp.weight_numel
        self.scalar = (
            specialize
            and self.fin == 320
            and self.fout == 192
            and paths
            == (Path(0, 0, 128, 1, 1, slice(0, 128)), Path(1, 1, 64, 3, 1, slice(128, 192)))
            and [(i.i_in1, i.i_in2) for i in tp.instructions] == [(0, 0), (1, 1)]
            and [(n, ir.dim) for n, ir in tp.irreps_in2] == [(1, 1), (1, 3)]
        )
        self.probes = max((p.din + p.channels - 1) // p.channels for p in paths)
        self.nbasis = sum(p.din * p.dout for p in paths)
        if self.scalar:
            seed = np.zeros((3, self.fin))
            seed[0, :128] = 1.0
            seed[:, 128:] = np.tile(np.eye(3), (1, 64))
            self.seed = seed
            return
        seed = np.zeros((self.probes, self.fin))
        src = tp.irreps_in1.slices()
        dst = tp.irreps_out.slices()
        for (m, ir), sl in zip(tp.irreps_in1, src, strict=True):
            for i in range(min(ir.dim, self.probes * m)):
                seed[i // m, sl.start + (i % m) * ir.dim + i] = 1.0
        self.seed = seed
        offset = 0
        work = []
        take = []
        for p in paths:
            base = dst[p.target].start
            for i in range(p.din):
                start = (i // p.channels) * self.fout + base + (i % p.channels) * p.dout
                take.extend(range(start, start + p.dout))
            width = p.channels * p.dout
            for f in range(0, width, 128):
                work.append(
                    (src[p.source].start, base, p.weight.start, offset, p.din, p.dout, f, width)
                )
            offset += p.din * p.dout
        if len(work) > 65535 or offset >= 2**30:
            raise Unavailable("angular table too large")
        self.work = np.array(work, dtype=np.int32)
        self.take = np.asarray(take, dtype=np.int64)

    @torch.no_grad()
    def bind(self, angular, weights, *, probe_bytes=32 << 20):
        """Construct only the small per-edge basis. Probe in bounded edge batches."""
        dev = current(angular.device)
        e = len(angular)
        if (
            angular.shape != (e, self.tp.irreps_in2.dim)
            or weights.shape != (e, self.nw)
            or weights.device != dev
            or weights.dtype != torch.float64
            or angular.dtype != weights.dtype
            or not e
            or probe_bytes < 1
        ):
            raise ValueError("invalid angular data")
        seed = torch.as_tensor(self.seed, device=dev)
        w = weights.detach().contiguous()
        if self.scalar:
            basis = self.tp(seed[None], angular[:, None], w[:, None]).contiguous()
            if basis.shape != (e, 3, 192):
                raise ValueError("unexpected scalar tensor product output")
            return Bound(self, basis, None, None)
        take = torch.as_tensor(self.take, device=dev)
        stride = max(1, probe_bytes // (8 * (self.probes * self.fout + self.nw)))
        # A single index_select replaces a concatenation over many strided pieces.
        basis = angular.new_empty(e, self.nbasis)
        for low in range(0, e, stride):
            stop = min(e, low + stride)
            a = angular[low:stop]
            if self.probes == 1:
                response = self.tp(seed.expand(len(a), -1), a, torch.ones_like(w[low:stop]))
            else:
                response = self.tp(seed[None], a[:, None], torch.ones_like(w[low:stop, None]))
                response = response.reshape(len(a), -1)
            if response.shape != (len(a), self.probes * self.fout) or response.dtype != w.dtype:
                raise ValueError("native tensor product changed layout or precision")
            torch.index_select(response, 1, take, out=basis[low:stop])
            del response
        return Bound(self, basis, w, torch.as_tensor(self.work, device=dev))


class Bound:
    """One-build coefficients. Apply to all links targeting an output slice."""

    def __init__(self, plan, basis, w, work):
        self.plan, self.basis, self.w, self.work = plan, basis, w, work
        self.kernel = module("images.cu")
        tensors(basis.device, (torch.float64, (basis,) if plan.scalar else (basis, w)))

    def add(self, x, links, out, *, first=0):
        """out is initialized, e.g. with the +/− geometric derivative."""
        p = self.plan
        if (
            x.shape != (links.inputs, 3, p.fin)
            or out.shape != (len(out), 3, p.fout)
            or not 0 <= first < first + len(out) <= links.count
            or links.edges != len(self.basis)
            or links.ids.device != x.device
            or links.ptr.device != x.device
        ):
            raise ValueError("wrong tangent or link shape")
        read = (self.basis,) if p.scalar else (self.basis, self.w)
        tensors(self.basis.device, (torch.float64, (x, out, *read)))
        if p.scalar:
            self.kernel.launch(
                "scalar_image",
                (len(out), 1, 1),
                (192, 1, 1),
                x,
                self.basis,
                links.ids,
                links.ptr,
                out,
                first,
            )
        else:
            self.kernel.launch(
                "transport",
                (len(out), len(self.work), 1),
                (128, 1, 1),
                x,
                self.basis,
                self.w,
                links.ids,
                links.ptr,
                self.work,
                out,
                p.fin,
                p.fout,
                p.nbasis,
                p.nw,
                first,
            )
