"""Numerical and destructive controls for the three real-space CUDA operations."""

import json
from functools import partial

import numpy as np
import torch
from e3nn import o3

from mosaic._images import ImageAccumulator
from mosaic._support import Support
from mosaic.gpu._angular import AngularPlan
from mosaic.gpu._images import Grid, Images, Links
from mosaic.gpu._runtime import Unavailable


def check(tag, x, y):
    error = float((x - y).abs().max())
    print(json.dumps({"test": tag, "error": error}))
    if not error < 2e-11:
        raise AssertionError(tag)


def reject(kind, fn):
    try:
        fn()
    except kind:
        return
    raise AssertionError("invalid input accepted")


def product(source, angular, dest, paths):
    return (
        o3.TensorProduct(
            source,
            angular,
            dest,
            [(*path, "uvu", True) for path in paths],
            internal_weights=False,
            shared_weights=False,
        )
        .double()
        .cuda()
    )


def angular():
    # A scrambled weight order, unequal multiplicities and multiple probes.
    more = product("2x2e+3x0e", "1x0e+1x2e", "3x2e+2x0e+2x2e", [(0, 1, 1), (1, 1, 0), (0, 0, 2)])
    special = product("128x0e+64x1e", "1x0e+1x1e", "128x0e+64x0e", [(0, 0, 0), (1, 1, 1)])
    bad = product("4x0e", "1x0e", "4x0e", [(0, 0, 0), (0, 0, 0)])
    reject(Unavailable, partial(AngularPlan, bad))
    edge = np.array([3, 2, 2, 0, 1, 3, 0, 3, 3, 1, 2])
    src = np.array([0, 5, 3, 2, 3, 4, 1, 2, 1, 3, 0])
    dst = np.array([1, 6, 1, 6, 0, 2, 3, 5, 4, 6, 1])
    links = Links(edge, src, dst, (4, 6, 8), "cuda:0")
    reject(IndexError, partial(Links, edge, src - 1, dst, (4, 6, 8), "cuda:0"))
    reject(IndexError, partial(Links, edge, src, dst, (4, 6, 6), "cuda:0"))
    reject(IndexError, partial(Links, edge, src, dst, (3, 6, 8), "cuda:0"))
    for n, (tp, adapt) in enumerate([(more, False), (special, True), (special, False)]):
        plan = AngularPlan(tp, specialize=adapt)
        assert plan.scalar == adapt and plan.probes == (3 if n == 0 else 1)
        x = rand(6, 3, plan.fin)
        w = rand(4, plan.nw)
        w[2] = 0
        a = rand(4, tp.irreps_in2.dim)
        y = rand(8, 3, plan.fout)
        ref = y.clone()
        ref.index_add_(
            0, torch.as_tensor(dst, device="cuda"), tp(x[src], a[edge, None], w[edge, None])
        )
        op = plan.bind(a, w, probe_bytes=100)
        got = y.clone()
        op.add(x, links, got)
        check("angular-" + str(n), ref, got)
        tiled = y.clone()
        for lo in (0, 3, 6):
            op.add(x, links, tiled[lo : lo + 3], first=lo)
        assert torch.equal(got, tiled)
        reject(ValueError, partial(op.add, x.float(), links, got))
        reject(ValueError, partial(op.add, x, links, got, first=1))
        reject(ValueError, partial(op.add, x.requires_grad_(), links, got))
        reject(ValueError, partial(plan.bind, a, w.float()))


def images():
    # Nonorthogonal, directed edge incidences including self-images.
    p = Support(
        3,
        np.array([0, 1, 2, 1, 2, 1]),
        np.array([1, 0, 0, 2, 1, 1]),
        np.array([[0, 0, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 0]]),
        2,
    )
    # A zero-shift self edge is permitted by Support for this algebra test.
    for pad in (False, True):
        pos = Images(p, 2, torch.device("cuda:0"), padded=pad)
        grid = Grid(p, "cuda:0", return_bytes=1)
        ref = ImageAccumulator(p, "cuda:0")
        b = rand(len(p.src), 3, 67)
        prev = rand(pos.links.inputs, 3, 67)
        grid_sign = -1.0 if pad else 1.0
        pos.add_mixed(grid.grid, b, prev, sign=grid_sign)
        for i, edges in enumerate(p.edges):
            c, mapping = p.gather(2, i)
            l, r = (torch.as_tensor(z, device="cuda") for z in p.pairs(2, i))
            for k, e in enumerate(edges):
                j = p.src[e]
                m = p.counts[1][j]
                start = j * max(p.counts[1]) if pad else p.cuts[1][j]
                H = b[e] @ prev[start : start + m].flatten(0, 1).T
                ref.add(l[c[k] : c[k] + 1], r[mapping[k]], H, 2 * grid_sign)
                ref.add(l[:1], r[mapping[k]], H, -2 * grid_sign)
        check("mixed", ref.grid, grid.grid)
        if pad:
            w = pos.width
            a = rand(p.n, 3 * w, 3 * w)
            l, r = pos.pairs.view(2, p.n, w)
            grid.add(l[:, 1:], r[:, :-1], a[:, 3:, :-3], -2.0)
            for i in range(p.n):
                ref.add(l[i, 1:], r[i, :-1], a[i, 3:, :-3], -2.0)
            check("batched-scatter", ref.grid, grid.grid)
        r1, a1 = grid.finish()
        r2, a2 = ref.finish(quadratic=True)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_allclose(a1, a2, rtol=0, atol=2e-11)
        grid.grid[0, 0] = torch.nan
        reject(ValueError, grid.finish)


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.float64)


if __name__ == "__main__":
    torch.manual_seed(13079)
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        angular()
        images()
    print('{"passed":true}')
