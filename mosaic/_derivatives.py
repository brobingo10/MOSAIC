"""Shared autograd primitives for independent receiver and field variations."""

import torch


def batched_rows(output, inputs, start, stop, *, allow_unused=False):
    """VJPs for a slice of flattened output coordinates. Release the final tape."""
    seeds = output.new_zeros(stop - start, output.numel())
    seeds.diagonal(offset=start).fill_(1)
    retain = stop < output.numel()

    def vjp(seed):
        values = torch.autograd.grad(
            output, inputs, grad_outputs=seed, retain_graph=retain, allow_unused=allow_unused
        )
        if not allow_unused:
            return values
        # Affine or constant updates can have disconnected second derivatives.
        return tuple(
            torch.zeros_like(x) if v is None else v for x, v in zip(inputs, values, strict=True)
        )

    return torch.vmap(vjp)(seeds.view(-1, *output.shape))


def check_features(y, n):
    if y.dtype != torch.float64 or len(y) != n or not y.numel() or not torch.isfinite(y).all():
        raise ValueError("each step must give finite FP64 features for every receiver")
    return y.reshape(n, -1)


def primal(crystal, plan, embedding, update):
    dev = embedding.device
    src, dst = (torch.as_tensor(x, dtype=torch.long, device=dev) for x in (plan.src, plan.dst))
    edges = torch.stack((dst, src))
    x = torch.tensor(crystal.positions, device=dev, requires_grad=True)
    vectors = x[src] - x[dst] - torch.as_tensor(plan.S @ crystal.cell, device=dev)
    states = [check_features(embedding.detach(), plan.n).requires_grad_()]
    for k in range(1, plan.depth + 1):
        y = update(k, slice(None), states[-1], vectors, edges, plan.n)
        states.append(check_features(y, plan.n))
    if states[-1].shape != (plan.n, 1):
        raise ValueError("last step must give one energy per site")
    energy = states[-1].sum()
    if not all(s.requires_grad for s in states[1:]):
        raise ValueError("a hidden layer is disconnected from the energy")
    force, *adjoints = torch.autograd.grad(energy, (x, *states[1:]), allow_unused=True)
    if force is None or any(a is None for a in adjoints):
        raise ValueError("energy disconnected from positions or a hidden layer")
    vectors = vectors.detach()
    return [s.detach() for s in states], adjoints, energy.item(), -force.cpu().numpy(), vectors


def contract_rows(y, u, adjoint, propagate, batch):
    """One seed per local coordinate, simultaneously in all receivers.

    There is no path from y[i] to u[j] or a[j] for j != i. Thus summing
    g over receivers before taking its VJPs loses no cross term.
    """
    a = adjoint.detach().requires_grad_(propagate)
    anchor = (u.square().sum() + u.sum() * a.sum()) * 0
    (g,) = torch.autograd.grad((y * a).sum() + anchor, u, create_graph=True)
    g = g.sum(0).flatten()
    inputs = (u, a) if propagate else (u,)
    step = 3 if batch is None else 3 * batch
    for lo in range(0, len(g), step):
        hi = min(lo + step, len(g))
        if batch is None:
            result = [
                torch.autograd.grad(g[row], inputs, retain_graph=row + 1 < len(g))
                for row in range(lo, hi)
            ]
            yield lo, hi, tuple(torch.stack(p) for p in zip(*result, strict=True))
        else:
            yield lo, hi, batched_rows(g, inputs, lo, hi)


def _gradient(y, x, adj):
    """Row pullback with a differentiable copy of the incoming adjoint."""
    a = adj.detach().requires_grad_()
    anchor = 0 * (x.square().sum() + x.sum() * a.sum())
    (g,) = torch.autograd.grad((a * y).sum() + anchor, x, create_graph=True)
    return g, a


def directions(y, x, adj):
    """Return a batched map taking each row's tangents to H dx and J dx."""
    g, a = _gradient(y, x, adj)

    def pull(seed):
        return torch.autograd.grad(g, (x, a), seed, retain_graph=True)

    return torch.vmap(pull, in_dims=1, out_dims=(1, 1))


def partials(y, x, adj, batch):
    """Independent-row Jacobian and adjoint-contracted Hessian in feature space."""
    g, a = _gradient(y, x, adj)
    g = g.sum(0)
    width = len(g)
    if x.is_cuda and width <= 6:
        # A shared scripted angular basis can already have a cached CUDA
        # backward which needs concrete storage. At most two bond vectors
        # are involved in these partials, so use ordinary seeds.
        result = [
            torch.autograd.grad(v, (x, a), retain_graph=k + 1 < width) for k, v in enumerate(g)
        ]
        h, j = zip(*result, strict=True)
        return torch.stack(j, 1), torch.stack(h, 1)
    curvature = x.new_empty((len(x), width, width))
    jacobian = x.new_empty((len(x), width, y.size(1)))
    for start in range(0, width, batch):
        stop = min(width, start + batch)
        h, j = batched_rows(g, (x, a), start, stop)
        curvature[:, start:stop] = h.transpose(0, 1)
        jacobian[:, start:stop] = j.transpose(0, 1)
    return jacobian, curvature
