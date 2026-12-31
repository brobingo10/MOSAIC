"""Uncontracted two-jet of the first MACE density interaction, in bond coordinates.

Preserves the dependence of every hidden channel on independent bond variables.
CPU FP64, bounded number of low-degree receivers per chunk.
"""

from types import SimpleNamespace

import torch
from torch.nn.functional import one_hot

from mosaic import _omat

from .root_jet import ModelView


def attrs(backend, types):
    return one_hot(types, len(backend.species)).double()


def interface(model, attr, h, n, src, dst, head=0):
    view = ModelView(model, attr, n, h)
    return SimpleNamespace(
        model=view,
        attrs=attr[:n],
        n=n,
        src=src,
        dst=dst,
        edge=torch.stack([src, dst]),
        head_index=head,
        heads=src.new_full((n,), head),
    )


def first_pass(net, types, r, src, dst, roots):
    """Group all receivers first. Incoming edges are in receiver-major order."""
    sel = torch.as_tensor(roots, dtype=torch.int64)
    inverse = torch.full((len(types),), -1, dtype=torch.int64)
    inverse[sel] = torch.arange(len(sel))
    unused = torch.where(inverse < 0)[0]
    inverse[unused] = len(sel) + torch.arange(len(unused))
    order = torch.cat((sel, unused))
    attr = attrs(net, types[order])
    edges = inverse[src], inverse[dst]
    h = net.model.node_embedding(attr)
    obj = interface(net.model, attr, h, len(sel), *edges, head=net.head_index)
    if torch.max(edges[1]) >= len(sel) or len(torch.unique(sel)) != len(sel):
        raise ValueError("invalid partial front")
    lr, hidden, _y = _omat.forward(obj, 0, h, r)
    if lr.residual or lr.gate_input is not None or lr.pair is None:
        raise ValueError("unsupported first interaction")
    lr.active_dst = edges[1]
    return lr, hidden, attr[: len(sel)]


def local_derivatives(lr):
    """The edge Hessians do not depend on neighboring edges.

    Differentiate the first contraction in the adjoint seeds to recover the
    uncontracted arrays. Sum independent edges before each basis sweep.
    """
    a = torch.zeros_like(lr.m, requires_grad=True)
    b = torch.zeros_like(lr.rho, requires_grad=True)
    (g,) = torch.autograd.grad(
        (lr.m, lr.rho, lr.pair), lr.r, (a, b, torch.ones_like(lr.pair)), create_graph=True
    )
    jm, jd, hp = torch.autograd.grad(
        g.sum(0), (a, b, lr.r), torch.eye(3), is_grads_batched=True, create_graph=True
    )
    hm, hd = torch.autograd.grad(
        hp.sum(1), (a, b), torch.eye(9).view(9, 3, 3), is_grads_batched=True
    )

    def row(x):
        return x.detach().transpose(0, 1).contiguous()

    return row(jm), row(jd), g.detach(), row(hm), row(hd), row(hp)


def diagonal(terms, degree):
    """Embed the per-edge 3 by 3 Hessians into independent bond variables."""
    h = terms.view(degree, 3, 3, -1)
    idx = torch.arange(degree)
    out = terms.new_zeros((degree, 3, degree, 3, h.shape[-1]))
    out[idx, :, idx] = h
    return out.flatten(0, 1).flatten(1, 2)


@torch.no_grad()
def compose(lr, attr, rows, degree, i):
    jm, jd, gp, hm, hd, hp = [x[i * degree : (i + 1) * degree] for x in rows]
    s = 3 * degree
    d, z = lr.d[i], lr.z[i]
    jd = jd.view(s, 1)
    dz = (lr.layer.linear(jm.flatten(0, 1)) - jd * z) / d
    hz = diagonal((lr.layer.linear(hm.flatten(0, 1)) - hd.flatten(0, 1) * z) / d, degree)
    hz -= (dz[None] * jd[:, None] + dz[:, None] * jd[None]) / d

    def apply(x):
        return lr.layer.reshape(_omat.element(lr, x, attr[i]))

    f = apply(dz)
    ff = apply(hz.flatten(0, 1))
    df, ddf = [], []
    # Features are channel-major, and each polynomial acts independently on its channel.
    for jac, half in lr.ops:
        df.append(torch.einsum("scj,coj->sco", f, jac[i]).flatten(1))
        line = torch.einsum("scj,coj->sco", ff, jac[i])
        product = torch.einsum("sci,coij,tcj->stco", f, 2 * half[i], f)
        ddf.append((line + product.flatten(0, 1)).flatten(1))
    jh = lr.product.linear(torch.cat(df, dim=1))
    hh = lr.product.linear(torch.cat(ddf, dim=1)).view(s, s, -1)
    return (torch.cat([jh, gp.reshape(s, 1)], 1), torch.cat([hh, diagonal(hp, degree)], 2))
