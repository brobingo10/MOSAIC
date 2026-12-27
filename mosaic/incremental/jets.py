"""Cache immutable, uncontracted first derivatives in signed bond order (CPU)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch


@lru_cache(maxsize=16)
def _indices(width):
    i, j = torch.triu_indices(width, width)
    packed = torch.arange(len(i))
    expand = torch.empty((width, width), dtype=torch.long)
    expand[i, j] = expand[j, i] = packed
    return i, j, expand


def payload(degree, channels):
    w = 3 * degree
    return 8 * channels * (1 + w + w * (w + 1) // 2)


@dataclass(frozen=True)
class First:
    """Slot ordering fixes each row of the free-channel Jacobian and curvature."""

    slots: tuple
    value: torch.Tensor
    grad: torch.Tensor
    triangle: torch.Tensor

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.value, self.grad, self.triangle))

    @classmethod
    def make(cls, slots, value, gradient, hessian):
        w = 3 * len(slots)
        c = value.numel()
        if (
            not w
            or not c
            or value.shape != (c,)
            or gradient.shape != (w, c)
            or hessian.shape != (w, w, c)
        ):
            raise ValueError("incompatible first-jet coordinates")
        if not all(
            t.dtype == torch.float64
            and not t.requires_grad
            and t.device.type == "cpu"
            and torch.isfinite(t).all()
            for t in (value, gradient, hessian)
        ):
            raise ArithmeticError("invalid first derivative cache")
        if not torch.allclose(hessian, hessian.transpose(0, 1), rtol=0.0, atol=1.0e-9):
            raise ArithmeticError("nonsymmetric free-channel second derivative")
        # Polarize each quadratic form only after checking both derivatives.
        # An arbitrary new seed can then be applied to all channels before expansion.
        i, j, _ = _indices(w)
        tri = (hessian[i, j] + hessian[j, i]) * 0.5
        obj = cls(slots, value.clone(), gradient.contiguous().clone(), tri)
        if obj.bytes != payload(len(slots), c) or not torch.isfinite(tri).all():
            raise ArithmeticError("invalid packed first derivative cache")
        return obj

    def curvature(self, seed):
        if seed.shape != self.value.shape:
            raise ValueError("wrong adjoint shape")
        return (self.triangle @ seed)[_indices(len(self.grad))[2]]


@lru_cache(maxsize=16)
def incidence(degree):
    """Map independent center and neighbor displacements to bond changes."""
    return torch.cat(
        (
            -torch.eye(3, dtype=torch.float64).repeat(degree, 1),
            torch.eye(3 * degree, dtype=torch.float64),
        ),
        dim=1,
    )
