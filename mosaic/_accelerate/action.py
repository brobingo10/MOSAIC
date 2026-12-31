"""Optional packed linear maps. Endpoint conventions follow v0.6.1 _linear."""

import numpy as np
import torch
from torch.nn import functional as F

from mosaic._linear import _unbiased
from mosaic._portable import _SchNetStep

from . import Unsupported
from .angular import Packed
from .endpoints import angular


def tangent_linear(linear, suffix):
    """Return the action of an unbiased linear map on its variable arguments."""
    if not _unbiased(linear):
        raise Unsupported("bias in a tangent map")
    if suffix == 0:
        return linear
    if type(suffix) is not int or suffix < 0:
        raise Unsupported("invalid constant input width")
    return lambda t: linear(F.pad(t, (0, suffix)))


class Action:
    """Move the receiver linear map after the sum and reuse the lifted sender."""

    def __init__(self, up, kernel, down, skip):
        self.up, self.kernel, self.down, self.skip = up, kernel, down, skip

    def messages(self, x):
        if isinstance(self.kernel, Packed):
            return self.kernel.apply(x)
        return x * self.kernel[:, None, :]

    def check(self, prev, src, sender, partial, a):
        # Against differentiation of the actual one-edge preactivation. No
        # agreement with a reconstruction of the same packed action suffices.
        probe = (
            torch.arange(len(prev) * prev.size(-1), dtype=prev.dtype, device=prev.device)
            .cos()
            .view(len(prev), 1, -1)
        )
        y = self.down(self.messages(self.up(probe)[src]))
        local = self.skip(probe)
        if local is None:
            local = y.new_zeros((len(prev), 1, y.size(-1)))
        z = torch.cat((local, y))[:, 0]
        expected = torch.autograd.grad(partial, a, probe[:, 0][sender], retain_graph=True)[0]
        torch.testing.assert_close(z, expected, rtol=1e-10, atol=1e-11)

    def _scatter(self, up, src, dest, slots):
        size = self.kernel.width if isinstance(self.kernel, Packed) else up.size(2)
        out = up.new_zeros(slots, 3, size)
        stride = min(64, max(1, 2**20 // (len(src) * 3 * size)))
        for low in range(0, dest.size(1), stride):
            end = min(low + stride, dest.size(1))
            x = up[:, 3 * low : 3 * end][src]
            y = self.messages(x)
            out.index_add_(0, dest[:, low:end].flatten(), y.reshape(-1, 3, size))
        return out

    def transport(self, p, prev, src, dest, dz, *, fused=False):
        up = self.up(prev)
        width = dz.size(0) // p.n
        if fused:
            from .nequip_cpu import transport

            transport(self.kernel, self.down, p, up, src, dest, dz)
        else:
            out = self._scatter(up, src, dest, dz.size(0))
            dz += self.down(out.flatten(0, 1)).view_as(dz)
        residual = self.skip(prev)
        if residual is not None:
            dz.view(p.n, 3 * width, -1)[:, : prev.size(1)] += residual

    def incoming(self, p, k, prev, frames, dz, *, abbreviated=False):
        """Gather only links that feed representative input slots.

        Full incoming neighborhoods, no within-slot edge orbit substitution.
        The old state is available in each source's physical orientation.
        """
        up = self.up(prev).view(p.n, -1, 3, self.up_width)
        local = self.skip(prev)
        if local is not None:
            local = local.view(p.n, -1, 3, local.size(-1))
        padded = torch.cat([up.flatten(0, 1), up.new_zeros((1, 3, up.size(-1)))])
        width = dz.size(0) // (len(frames) if abbreviated else p.n)
        size = self.kernel.width if isinstance(self.kernel, Packed) else up.size(-1)
        # Unequal channel multiplicities and arbitrary path order are allowed.
        groups = list(self.kernel.grouped()) if isinstance(self.kernel, Packed) else []
        for m0, f in enumerate(frames):
            i = f.i
            edges = p.edges[i]
            _, mapped = p.gather(k, i)
            idx = np.full((len(edges), len(f.rep)), len(padded) - 1, dtype=np.int64)
            # Use compact destinations. Padding points at the permanent zero.
            for e, (edge, order) in enumerate(zip(edges, mapped, strict=True)):
                inv = np.full(f.size, len(padded) - 1, dtype=np.int64)
                inv[order] = p.src[edge] * up.size(1) + np.arange(len(order))
                idx[e] = inv[f.rep]
            stride = max(1, min(len(f.rep), 2**20 // (size * 3 + len(edges) * 3 * up.size(-1))))
            for start in range(0, len(f.rep), stride):
                stop = min(start + stride, len(f.rep))
                columns = f.rep[start:stop]
                lifted = padded[idx[:, start:stop]].flatten(1, 2)
                if not groups:
                    raw = (lifted * self.kernel[edges, None]).sum(0)
                else:
                    value = [None] * len(self.kernel.dst)
                    rows = lifted.size(1)
                    for sl, terms, weights in groups:
                        m, d = terms[0].channels, terms[0].din
                        X = lifted[:, :, sl].reshape(len(edges), rows, m, d)
                        B = X.permute(2, 1, 0, 3).reshape(m, rows, -1)
                        A = weights[edges].transpose(0, 1).reshape(m, len(edges) * d, -1)
                        blocks = torch.bmm(B, A).transpose(0, 1)
                        for term, out in zip(
                            terms, blocks.split([t.dout for t in terms], -1), strict=True
                        ):
                            value[term.target] = out.flatten(1)
                    raw = torch.cat(value, 1)
                target = m0 * width + np.arange(start, stop) if abbreviated else i * width + columns
                dz[target] += self.down(raw).view(len(columns), 3, -1)
                if local is not None:
                    valid = columns < p.counts[k - 1][i]
                    dz[target[valid]] += local[i, columns[valid]]


def packed_action(step, types, link, r, cached=None, *, fused=False):
    """Small extraction boundary. Numerical transport is shared."""
    if type(step) is _SchNetStep:
        if cached is None:
            length = r.norm(dim=1)
            weights = (
                step.filters(step.expansion(length))
                * (0.5 * (torch.cos(length * torch.pi / step.cutoff) + 1))[:, None]
            )
        else:
            weights = cached["filter"]
        result = Action(
            lambda t: F.linear(t, step.sender.weight),
            weights,
            lambda t: F.linear(t, step.receiver.weight),
            lambda t: None,
        )
        result.up_width = weights.size(1)
        return result

    op = angular(step)
    data, attrs = op.features(types, link, r, cached)
    weights = op.radial(data[op.radial_key])
    kernel = Packed(op.tp, data[op.angular_key], weights)
    scale = op.normalize(types, r)
    pre = tangent_linear(op.up, op.up_tail)
    post = tangent_linear(op.down, op.down_tail)
    if op.norm is not None:
        scale = scale[:, None]
    up = pre if op.norm is None and op.scale == 1.0 else lambda t: pre(t) * scale
    down = post if op.denominator is None else lambda t: post(t / op.denominator)

    def skip(x):
        return op.local(x, attrs[:, None, :] if op.attribute_skip else None)

    result = Action(up, kernel, down, skip)
    if fused and op.attribute_skip:
        from .nequip_cpu import fixed_skip

        result.skip = fixed_skip(op.skip, attrs)
    result.up_width = op.tp.irreps_in1.dim
    return result
