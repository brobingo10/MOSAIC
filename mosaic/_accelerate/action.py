"""Optional packed linear maps. Endpoint conventions follow v0.6.1 _linear."""

import numpy as np
import torch
from torch.nn import functional as F

from mosaic._linear import _unbiased

from . import Unsupported
from .angular import Packed, fixed_tail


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
            from .nequip_cpu import accumulate

            out = accumulate(self.kernel, up, src, dest, dz.size(0))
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
    if hasattr(step, "conv"):
        conv = step.conv
        if not _unbiased(conv.linear_1, conv.linear_2):
            raise Unsupported("biased lift")
        attrs = step.embed({"atom_types": types})["node_attrs"]
        d = cached
        if d is None:
            d = {"atom_types": types, "edge_index": link, "edge_vectors": r, "node_attrs": attrs}
            for module in step.basis:
                d = module(d)
        norm = getattr(conv, "avg_num_neighbors_norm", None)
        if norm is not None:
            scale = norm({"atom_types": types, "node_features": r.new_ones(len(types), 1)})[
                "node_features"
            ][:, None]
        elif hasattr(conv, "scatter_norm_factor"):
            scale = conv.scatter_norm_factor
            if scale is None:
                scale = 1.0
        else:
            raise Unsupported("unknown normalization")
        operator = Packed(conv.tp_scatter.tp, d["edge_attrs"], conv.edge_mlp(d["edge_embedding"]))
        result = Action(
            lambda t: conv.linear_1(t) * scale,
            operator,
            conv.linear_2,
            lambda t: conv.sc(t, attrs[:, None, :]) if conv.sc is not None else None,
        )
        if fused and conv.sc is not None:
            from .nequip_cpu import fixed_skip

            result.skip = fixed_skip(conv.sc, attrs)
        result.up_width = conv.tp_scatter.tp.irreps_in1.dim
        return result
    if hasattr(step, "block"):
        embed, intro, up, conv, down, _ = step.block
        if not _unbiased(getattr(intro, "linear", None)):
            raise Unsupported("biased local map")
        pre = tangent_linear(up.linear, fixed_tail(up, step.modal, step.nmodal))
        post = tangent_linear(down.linear, fixed_tail(down, step.modal, step.nmodal))
        d = embed({"edge_index": link, "edge_vec": r}) if cached is None else cached
        operator = Packed(
            conv.convolution, d[conv.key_filter], conv.weight_nn(d[conv.key_weight_input])
        )
        attrs = F.one_hot(types, step.width).double()[:, None, :]

        def skip(x):
            return (
                intro.fc_tensor_product(x, attrs)
                if hasattr(intro, "fc_tensor_product")
                else intro.linear(x)
            )

        result = Action(pre, operator, lambda t: post(t / conv.denominator), skip)
        result.up_width = conv.convolution.irreps_in1.dim
        return result
    if hasattr(step, "sender"):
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
    raise Unsupported("no packed action")
