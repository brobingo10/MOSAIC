"""Sparse, exact character checks on the stored e3nn coupling arrays.

The module-level argument for scalar nonlinearities, path/channel layout,
gates and the angular basis is separate. Inspect actual buffers, never
construct an ideal Clebsch-Gordan tensor in place of the stored one.
"""

import re
from itertools import product

import numpy as np

from . import Unsupported
from .angular import signs

D2 = [s for s in product((1, -1), repeat=3) if np.prod(s) == 1]
QUARTER = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
BASIS = re.compile(r"_w3j_(\d+)_(\d+)_(\d+)$")


def monomial(l, s=(1, 1, 1), quarter=False):
    """Row values of Y_l(diag(s) R_y(t*pi/2) v), as gather and multiplier."""
    perm = np.arange(2 * l + 1)
    scale = np.array(signs(l, s), dtype=np.int8)
    if quarter:
        for k in range(1, l + 1):
            if k % 2:
                perm[l - k], perm[l + k] = l + k, l - k
                scale[l - k] *= (-1) ** ((k - 1) // 2)
                scale[l + k] *= (-1) ** ((k + 1) // 2)
            else:
                scale[l - k] *= (-1) ** (k // 2)
                scale[l + k] *= (-1) ** (k // 2)
    return perm, scale


def intertwines(data, orders, s=(1, 1, 1), quarter=False):
    """All legs transform orthogonally. Trailing copy dimensions act trivially."""
    a = np.asarray(data)
    if a.shape[: len(orders)] != tuple(sum(2 * l + 1 for l in group) for group in orders):
        raise Unsupported("unrecognized coupling layout")
    val = a
    for j, group in enumerate(orders):
        pieces = []
        factors = []
        offset = 0
        for l in group:
            idx, w = monomial(l, s, quarter)
            pieces.append(idx + offset)
            factors.append(w)
            offset += len(w)
        val = val.take(np.concatenate(pieces), axis=j)
        shape = [1] * a.ndim
        shape[j] = offset
        val *= np.concatenate(factors).reshape(shape)
    return np.array_equal(a, val)


def coupling_buffers(model):
    """Identify angular constants and magnetic axes without moving tensors."""
    from mosaic._omat import product_irreps

    for name, t in model.named_buffers():
        match = BASIS.search(name)
        if match:
            yield name, t.detach(), [[int(x)] for x in match.groups()]
        elif "._compiled_main_left_right._tensor_constant" in name and t.ndim == 3:
            # Specialized e3nn graph modules can embed the contraction with its
            # three magnetic axes permuted. The dimensions still identify them.
            if not all(k % 2 == 1 for k in t.shape):
                raise Unsupported("unexpected optimized coupling")
            yield name, t.detach(), [[k // 2] for k in t.shape]
        elif ".symmetric_contractions." in name and ".U_matrix_" in name:
            nu = int(name.rsplit("_", 1)[1])
            # Product inputs have one magnetic axis per angular order.
            # Multiplicities share the same U tensor, so infer these axes
            # from the interaction, independently of hidden channel count.
            parts = name.split(".")
            k, sector = int(parts[1]), int(parts[-2])
            layer = model.interactions[k]
            features = product_irreps(layer)
            orders = [ir.l for _, ir in features]
            target_l = model.products[k].linear.irreps_in[sector][1].l
            target = [[target_l]] if target_l else []
            yield name, t.detach(), target + [orders] * nu


def stored_couplings(model):
    for name, data, orders in coupling_buffers(model):
        yield name, data.cpu().numpy(), orders


def verify(tensors, *, quarter=False):
    count = 0
    for name, data, orders in tensors:
        count += 1
        for q in D2[1:]:
            if not intertwines(data, orders, q):
                raise Unsupported(f"sign action forbidden by {name}")
        if quarter and not intertwines(data, orders, quarter=True):
            raise Unsupported(f"quarter action forbidden by {name}")
    return count


def _scalar_paths(net):
    """Scalar multiplication and inner products use no stored Wigner array.

    e3nn compiles those paths to ordinary products and sums. Require a
    scalar leg in every instruction, including the invariant output case.
    """
    if net.name == "nequip":
        ops = [layer.conv.tp_scatter.tp for layer in net.layers]
    elif net.name == "sevennet":
        ops = [block[2].convolution for block in net.blocks]
    else:
        return False
    for op in ops:
        if not op.instructions:
            return False
        for path in op.instructions:
            orders = sorted(
                (
                    op.irreps_in1[path.i_in1][1].l,
                    op.irreps_in2[path.i_in2][1].l,
                    op.irreps_out[path.i_out][1].l,
                )
            )
            if orders[0] != 0 or orders[1] != orders[2]:
                return False
    return True


def angular_law(net):
    # The remaining operations in these four reviewed families consist of
    # intertwiners, scalar pointwise operations, scalar gates and sums.
    if net.name not in ("mace", "tace", "nequip", "sevennet"):
        raise Unsupported("missing physical angular action")
    tensors = list(stored_couplings(net.model))
    if not verify(tensors) and not _scalar_paths(net):
        raise Unsupported("missing stored angular coefficients")
    if all(intertwines(t, orders, quarter=True) for name, t, orders in tensors):
        return "proper_axes"
    return "proper_signs"
