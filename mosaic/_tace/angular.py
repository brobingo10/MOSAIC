"""Cache fixed angular couplings and radial weights. No differentiated paths
are dropped. Each incoming site, scalar channel and angular sector becomes
a separate dense matrix multiplication for the tangent convolution.
"""

import numpy as np
import torch

from .linearize import channels, require


def channel_back(x, irreps):
    slices = []
    idx = 0
    for mul, ir in irreps:
        slices.append(x[:, :, idx : idx + ir.dim].flatten(1))
        idx += ir.dim
    return torch.cat(slices, dim=1)


def edge_map(e, n):
    # Padded rows of incoming/outgoing primitive edge indices.
    a = e.cpu().numpy()
    counts = np.bincount(a, minlength=n)
    idx = np.full((n, max(counts)), len(e), np.int64)
    for j in range(n):
        idx[j, : counts[j]] = np.flatnonzero(a == j)
    return torch.as_tensor(idx, device=e.device)


class Grouped:
    def __init__(self, jet, lr):
        tp = lr.layer.rejector.tp
        self.tp = tp
        n = jet.n
        e = len(jet.src)
        require(tp.irreps_in1.dim == 2304, "unexpected channel count")
        # Feed 36 individual inputs in independent multiplicity channels.
        unit = torch.eye(64, device=jet.device, dtype=jet.r.dtype)[:, :36].unsqueeze(0)
        x = channel_back(unit, tp.irreps_in1)
        base = channels(tp(x.expand(e, -1), lr.angular, torch.ones_like(lr.weights)), tp.irreps_out)
        M = base[:, :36].contiguous()
        w = lr.weights.view(e, -1, 64)
        dest = edge_map(jet.dst, n)
        self.slices = []
        paths = tp.instructions
        require(
            len(paths) == len(tp.irreps_out)
            and all(ins.connection_mode == "uvu" and ins.i_out == k for k, ins in enumerate(paths)),
            "unexpected TP paths",
        )
        # Padded slots have zero weights.
        C = [0]
        for _, ir in tp.irreps_out:
            C.append(C[-1] + ir.dim)
        for l, sl in enumerate(tp.irreps_in1.slices()):
            idx = [k for k, path in enumerate(paths) if path.i_in1 == l]
            sectors = [C[k + 1] - C[k] for k in idx]
            u = 2 * l + 1
            sub = torch.cat(
                [
                    M[:, l * l : (l + 1) ** 2, C[k] : C[k + 1]].unsqueeze(1)
                    * w[:, k, :, None, None]
                    for k in idx
                ],
                dim=-1,
            )
            sub = torch.nn.functional.pad(sub, (0, 0, 0, 0, 0, 0, 0, 1))
            A = sub[dest].permute(0, 2, 1, 3, 4).contiguous().view(n * 64, -1, sum(sectors))
            self.slices.append((sl, u, idx, sectors, A))
