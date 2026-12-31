"""Compress independent multiplicity channels of weighted tensor products.

An input irrep uses only its own magnetic width, even when many angular
orders coexist. The probe count depends on max ceil(d_in / multiplicity).
"""

from dataclasses import dataclass

import torch

from . import Unsupported


@dataclass(frozen=True)
class Path:
    source: int
    target: int
    channels: int
    din: int
    dout: int
    weight: slice


def path_layout(tp):
    if isinstance(tp, torch.jit.ScriptModule) or any(
        not hasattr(tp, name)
        for name in ("instructions", "weight_numel", "irreps_in1", "irreps_in2", "irreps_out")
    ):
        raise Unsupported("opaque tensor product")
    if getattr(tp, "internal_weights", True) or getattr(tp, "shared_weights", True):
        raise Unsupported("expected external per-edge weights")
    paths = []
    offset = 0
    for ins in tp.instructions:
        if not hasattr(ins, "i_in1"):
            raise Unsupported("opaque tensor product instruction")
        mul, x = tp.irreps_in1[ins.i_in1]
        copies, _ = tp.irreps_in2[ins.i_in2]
        out, y = tp.irreps_out[ins.i_out]
        if (
            ins.connection_mode != "uvu"
            or not ins.has_weight
            or copies != 1
            or out != mul
            or tuple(ins.path_shape) != (mul, 1)
            or mul < 1
        ):
            raise Unsupported("expected one uncoupled weighted uvu path per output")
        paths.append(Path(ins.i_in1, ins.i_out, mul, x.dim, y.dim, slice(offset, offset + mul)))
        offset += mul
    paths.sort(key=lambda p: p.target)
    if (
        [p.target for p in paths] != list(range(len(tp.irreps_out)))
        or not paths
        or offset != tp.weight_numel
    ):
        raise Unsupported("incomplete angular path cover")
    return paths


def scalar_channels(tp, paths):
    """Recognize the scalar and vector-dot packet after path_layout.

    Paths are in output order. Their weight slices still follow instruction
    order, so swapping the two instructions is valid only for generic uvu.
    """
    if len(tp.irreps_in1) != 2 or [(n, ir.dim) for n, ir in tp.irreps_in2] != [(1, 1), (1, 3)]:
        return None
    s, v = (n for n, _ in tp.irreps_in1)
    expected = (Path(0, 0, s, 1, 1, slice(0, s)), Path(1, 1, v, 3, 1, slice(s, s + v)))
    if (
        tp.irreps_in1.dim != s + 3 * v
        or tp.irreps_out.dim != s + v
        or tuple(paths) != expected
        or [(i.i_in1, i.i_in2, i.i_out) for i in tp.instructions] != [(0, 0, 0), (1, 1, 1)]
    ):
        return None
    return s, v


class Packed:
    def __init__(self, tp, angular, weights):
        self.layout = path_layout(tp)
        self.src = tp.irreps_in1.slices()
        self.dst = tp.irreps_out.slices()
        self.width = tp.irreps_out.dim
        if (
            len(angular) != len(weights)
            or weights.shape != (len(angular), tp.weight_numel)
            or angular.shape[1] != tp.irreps_in2.dim
            or angular.dtype != torch.float64
            or weights.dtype != angular.dtype
        ):
            raise ValueError("invalid angular data")
        self.probes = max((p.din + p.channels - 1) // p.channels for p in self.layout)
        chunks = [[] for p in self.layout]
        with torch.no_grad():
            for b in range(self.probes):
                seed = angular.new_zeros(1, tp.irreps_in1.dim)
                for (mul, ir), sl in zip(tp.irreps_in1, self.src, strict=True):
                    seed[:, sl].view(mul, ir.dim).diagonal(offset=b * mul).fill_(1.0)
                native = tp(seed.expand(len(angular), -1), angular, torch.ones_like(weights))
                for p in self.layout:
                    count = min(p.channels, p.din - b * p.channels)
                    if count > 0:
                        block = native[:, self.dst[p.target]].reshape(
                            len(angular), p.channels, p.dout
                        )
                        chunks[p.target].append(block[:, :count])
            self.kernels = [torch.cat(parts, 1) for parts in chunks]
            self.weights = weights
            # Challenge every edge, magnetic component, path and multiplicity.
            probe = (
                torch.arange(
                    len(angular) * tp.irreps_in1.dim, dtype=angular.dtype, device=angular.device
                )
                .reshape(len(angular), -1)
                .cos()
            )
            got = self.apply(probe[:, None])[:, 0]
            expected = tp(probe, angular, weights)
            torch.testing.assert_close(got, expected, atol=2e-11, rtol=2e-11)

    def apply(self, x):
        """x[edge, direction, feature] -> weighted unmixed output."""
        e, r = x.shape[:2]
        terms = []
        for p, K in zip(self.layout, self.kernels, strict=True):
            leg = x[:, :, self.src[p.source]].reshape(e, r * p.channels, p.din)
            v = torch.bmm(leg, K).reshape(e, r, p.channels, p.dout)
            terms.append((v * self.weights[:, None, p.weight, None]).flatten(2))
        return torch.cat(terms, dim=2)

    def grouped(self):
        """Return one block per input sector for a channelwise grouped convolution."""
        for source, sl in enumerate(self.src):
            terms = [p for p in self.layout if p.source == source]
            if terms:
                combined = torch.cat(
                    [
                        self.kernels[p.target][:, None] * self.weights[:, p.weight, None, None]
                        for p in terms
                    ],
                    dim=-1,
                )
                yield sl, terms, combined


def hidden_layout(step):
    """Only the representation of the continuing hidden state is needed."""
    if hasattr(step, "conv"):
        return step.gate.irreps_out
    if hasattr(step, "block"):
        return step.gate.gate.irreps_out
    return None


def signs(l, q):
    """Real e3nn components m=-l..l, y polar axis, for proper diagonal signs."""
    x, y, z = q
    if x * y * z != 1:
        raise ValueError("proper signs only")
    return [y ** (l - abs(m)) * (z**m if m >= 0 else x * z ** (-m - 1)) for m in range(-l, l + 1)]


def sectors(irreps):
    if irreps is None:
        return None
    return [(mul, ir.l) for mul, ir in irreps]


def fixed_tail(module, label, count):
    """Number of fixed scalar inputs appended by an audited IrrepsLinear endpoint.

    The primal embedding is still evaluated by the original module with its
    actual fidelity label. Admitting a tangent action does not evaluate it.
    """
    tail = getattr(module, "num_modalities", None)
    if type(tail) is not int or tail < 0:
        raise Unsupported("unknown constant suffix")
    if tail <= 1:
        return 0
    if (
        type(label) is not int
        or not 0 <= label < count
        or count != tail
        or getattr(module, "key_modal_attr", None) != "modal_attr"
        or getattr(module, "_is_batch_data", True)
    ):
        raise Unsupported("requires a fixed one-hot modality")
    base = getattr(module, "_irreps_in_wo_modal", None)
    actual = getattr(module.linear, "irreps_in", None)
    if (
        actual is None
        or base is None
        or actual.dim != base.dim + tail
        or tuple(actual)[:-1] != tuple(base)
        or tuple(actual)[-1] != (tail, (0, 1))
    ):
        raise Unsupported("constant inputs must be a trailing trivial representation")
    return tail
