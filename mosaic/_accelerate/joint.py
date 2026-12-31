"""joint local differentiation at independent bonds. Dual leaves give Jacobians."""

from dataclasses import dataclass

import torch
from torch.autograd import grad


@dataclass
class LocalJet:
    gradient: torch.Tensor
    curvature: torch.Tensor
    jacobians: tuple
    mixed: tuple


def component_rows(g, inputs, *, retain=False, batched=True, strict=False):
    """All rows of g are independent in these inputs, or in mapped private slots.

    Some certified operators have affine terms with zero second derivative.
    Where the program instead requires every path, preserve autograd's error
    on a disconnected input. Select scalar seeds before calling a scripted
    backward that cannot run under vmap.
    """
    total = g.sum(0)
    width = total.numel()
    if not strict and not total.requires_grad:
        return tuple(x.new_zeros(len(x), width, *x.shape[1:]) for x in inputs)
    if batched:
        seed = torch.eye(width, dtype=g.dtype, device=g.device)
        rows = grad(
            total, inputs, seed, is_grads_batched=True, allow_unused=not strict, retain_graph=retain
        )
        return tuple(
            x.new_zeros(len(x), width, *x.shape[1:])
            if r is None
            else r.transpose(0, 1).contiguous()
            for x, r in zip(inputs, rows, strict=True)
        )
    pieces = [
        grad(d, inputs, allow_unused=not strict, retain_graph=retain or k + 1 < width)
        for k, d in enumerate(total)
    ]
    return tuple(
        torch.stack([torch.zeros_like(x) if v is None else v for v in values], 1)
        for x, values in zip(inputs, zip(*pieces, strict=True), strict=True)
    )


def geometry_gradient(r, outputs, duals, states=(), *, constant=(), strict=False):
    """Form the common bond gradient with fixed, independently addressable duals.

    Terms in constant carry frozen cotangents (e.g. an additive pair). Each
    state and dual is private. A row must depend on at most one geometry row,
    and the same private state must not enter distinct geometry rows. That
    locality is a property of the audited operator. Leaf identity alone
    cannot establish it. Strict programs use one dual row per bond. General
    affine programs can include separate local intercept slots.
    """
    if len(r.shape) != 2 or not r.is_leaf or not r.requires_grad or r.dtype != torch.float64:
        raise ValueError("expected private geometry leaves")
    if not len(outputs) == len(duals) or not outputs:
        raise ValueError("pair each message with its independent dual")
    leaves = (r, *duals, *states)
    if len({id(x) for x in leaves}) != len(leaves) or any(
        not x.is_leaf or not x.requires_grad or x.dtype != r.dtype or x.device != r.device
        for x in leaves
    ):
        raise ValueError("independent FP64 duals and sender leaves required")
    if strict and any(x.ndim == 0 or len(x) != len(r) for x in leaves[1:]):
        raise ValueError("expected one private row per bond")
    constant = tuple(constant)
    terms = tuple(zip(outputs, duals, strict=True)) + constant
    if any(
        out.shape != a.shape
        or out.dtype != r.dtype
        or a.dtype != r.dtype
        or out.device != r.device
        or a.device != r.device
        for out, a in terms
    ):
        raise ValueError("wrong dual shape, precision or device")
    if any(a.requires_grad for _, a in constant):
        raise ValueError("pair dual must be frozen")
    active = terms if strict else [(out, a) for out, a in terms if out.requires_grad]
    if active:
        y, w = zip(*active, strict=True)
        (g,) = grad(y, r, w, create_graph=True, allow_unused=not strict)
        if g is not None:
            return g
    return torch.zeros_like(r)


def joint_geometry(r, outputs, duals, states=(), *, constant=(), retain=False, batched=True):
    """One gradient in common geometry, then d components for all independent leaves."""
    states = tuple(states)
    g = geometry_gradient(r, outputs, duals, states, constant=constant)
    leaves = (r, *duals, *states)
    K, *parts = component_rows(g, leaves, retain=retain, batched=batched)
    # Batch status on the current stream. Avoid one host synchronization per leaf.
    valid = torch.stack([torch.isfinite(x).all() for x in [g, K, *parts]])
    if not bool(valid.all() & ((K - K.mT).abs().amax() <= 2.0e-9)):
        raise ArithmeticError("nonfinite or nonsymmetric joint bond derivative")
    return LocalJet(g.detach(), K, tuple(parts[: len(duals)]), tuple(parts[len(duals) :]))
