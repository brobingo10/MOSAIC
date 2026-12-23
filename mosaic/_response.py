"""Image chain rule for differentiable, one-hop PyTorch receiver functions."""

import numpy as np
import torch

from ._images import ImageAccumulator
from ._support import Support
from .ifc import Crystal, IFCs


def _evaluate(step, k, sites, features, vectors):
    y = step(k, sites, features, vectors).reshape(-1)
    if y.dtype != torch.float64 or not y.numel() or not torch.isfinite(y).all():
        raise ValueError("each step must return a finite FP64 scalar or vector")
    return y


def _project(plan, k, i, features, vectors, previous):
    """Construct z + U u using the independent displacement of each image."""
    device = features.device
    u = features.new_zeros((plan.counts[k][i], 3), requires_grad=True)
    col, mapped = plan.gather(k, i)
    bonds = vectors + u[torch.as_tensor(col, device=device)] - u[0]
    if previous:
        # Repeated paths select the same variable u, including paths through
        # different images of the same sender. The center stays at the prefix.
        changes = [u[: plan.counts[k - 1][i]].flatten() @ previous[i]]
        for edge, pos in zip(plan.edges[i], mapped, strict=True):
            j = plan.src[edge]
            changes.append(u[torch.as_tensor(pos, device=device)].flatten() @ previous[j])
        features = features + torch.stack(changes)

    return u, features, bonds


def _contract(y, u, adjoint, pair, acc, tile, *, propagate):
    """Differentiate f(z + U u) at u=0 with a detached, independent adjoint a.

    For g = d/du [a^T f(z + U u)], dg/da gives the propagated tangents
    and dg/du gives the contracted curvature for this receiver. Tangent
    rows are Cartesian input coordinates, columns are output features.
    """
    a = adjoint.detach().requires_grad_()
    # The zero term makes position-independent updates differentiable as well.
    (g,) = torch.autograd.grad(y @ a + 0 * u.sum() * a.sum(), u, create_graph=True)
    left, right = (torch.as_tensor(x, device=u.device) for x in pair)
    tangent = u.new_empty((u.numel(), y.numel())) if propagate else None
    for lo in range(0, len(u), tile):
        hi = min(lo + tile, len(u))
        rows = []
        for row in range(3 * lo, 3 * hi):
            # Purely affine steps have dg/du = 0.
            h, jac = torch.autograd.grad(
                g.flatten()[row], (u, a), retain_graph=row + 1 < u.numel(), allow_unused=True
            )
            rows.append(torch.zeros_like(u) if h is None else h)
            if tangent is not None:
                tangent[row] = jac
        acc.add(left[lo:hi], right, torch.stack(rows))
    return tangent


@torch.enable_grad()
def image_response(crystal: Crystal, plan: Support, embedding, step, metadata, *, tile=256) -> IFCs:
    """Differentiate a sum of scalar site energies at fixed graph and cell.

    step(k, sites, features, vectors) returns one receiver's state at
    1-based layer k. The first site is the receiver, followed by its
    incoming senders. Bond vectors are sender image minus receiver.
    """
    h = embedding.detach()
    if (
        h.ndim != 2
        or h.shape[0] != plan.n
        or not h.shape[1]
        or h.dtype != torch.float64
        or not torch.isfinite(h).all()
    ):
        raise ValueError("invalid node embedding")
    x = torch.tensor(crystal.positions, device=h.device, requires_grad=True)
    cell = torch.tensor(crystal.cell, device=h.device)
    sites = []
    vectors = []
    for i, edges in enumerate(plan.edges):
        ids = torch.as_tensor(np.r_[i, plan.src[edges]], device=h.device, dtype=torch.long)
        shift = torch.as_tensor(plan.S[edges], device=h.device, dtype=x.dtype)
        sites.append(ids)
        vectors.append(x[ids[1:]] - x[i] - shift @ cell)

    # The unperturbed adjoints are translation-invariant. Only this first
    # reverse sweep ties copies together. Its periodic Hessian is never used.
    states = [h.requires_grad_()]
    for k in range(1, plan.depth + 1):
        states.append(
            torch.stack(
                [
                    _evaluate(step, k, ids, states[-1][ids], vectors[i])
                    for i, ids in enumerate(sites)
                ]
            )
        )
    if states[-1].shape != (plan.n, 1):
        raise ValueError("last step must give one energy per site")
    energy = states[-1].sum()
    if not energy.requires_grad:
        raise ValueError("energy has no differentiable position dependence")
    gradients = torch.autograd.grad(energy, [x, *states[1:]], allow_unused=True)
    if gradients[0] is None:
        raise ValueError("energy has no differentiable position dependence")

    acc = ImageAccumulator(plan, h.device)
    previous = []
    for k, adj in enumerate(gradients[1:], 1):
        if adj is None:
            raise ValueError("a hidden layer is disconnected from the energy")
        current = []
        for i, ids in enumerate(sites):
            u, features, bonds = _project(
                plan, k, i, states[k - 1].detach()[ids], vectors[i].detach(), previous
            )
            y = _evaluate(step, k, ids, features, bonds)
            tangent = _contract(y, u, adj[i], plan.pairs(k, i), acc, tile, propagate=k < plan.depth)
            current.append(tangent)
        previous = current
    r, b = acc.finish()
    meta = dict(
        metadata,
        energy_eV=energy.item(),
        layers=plan.depth,
        dtype="float64",
        plan=plan.cost(),
        derivative="image-projected local second variations",
    )
    return IFCs(crystal, r, b, meta, -gradients[0].cpu().numpy())
