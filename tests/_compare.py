"""Accuracy gates and sensitive controls for the complete ordered IFC object."""

import numpy as np

from mosaic import calculate
from mosaic._comparison import WAVES, block_error, blocks, maximum

POINTS = np.vstack(
    [WAVES, [0.173, -0.397, 0.263], [0.321, 0.125, -0.191], WAVES[2] + [1, -2, 1], -WAVES[2]]
)


def check(a, b, *, mask=True, extended=False, cross_device=False):
    """Check all entries including one-sided nonzeros and frequency signs."""
    for key in ("cell", "positions", "numbers", "masses"):
        if not np.array_equal(getattr(a.crystal, key), getattr(b.crystal, key)):
            raise ValueError(key + " changed")
    for key in ("sha256", "head", "modal", "convention", "cutoff_A", "dtype", "layers", "device"):
        if (
            cross_device
            and key == "device"
            and {a.metadata.get(key), b.metadata.get(key)} == {"cpu", "cuda:0"}
        ):
            continue
        if a.metadata.get(key) != b.metadata.get(key):
            raise ValueError("model mismatch " + key)
    shifts = {tuple(r): j for j, r in enumerate(b.R)}
    n = len(a.crystal)

    def nonzero(v):
        return np.any(v.reshape(n, 3, n, 3) != 0, axis=(1, 3))

    err, disappeared, extra, total = 0.0, 0, 0, 0
    zero = np.zeros((3 * n, 3 * n))
    for r, x in zip(a.R, a.B, strict=True):
        j = shifts.pop(tuple(r), None)
        y = zero if j is None else b.B[j]
        nz, other = nonzero(x), nonzero(y)
        disappeared += int(np.sum(nz & ~other))
        extra += int(np.sum(~nz & other))
        total += int(np.sum(nz))
        err = max(err, maximum(x - y))
    for j in shifts.values():
        extra += int(np.sum(nonzero(b.B[j])))
        err = max(err, maximum(b.B[j]))
    ha, hb = a.hessian(POINTS), b.hessian(POINTS)
    va, vb = a.frequencies(POINTS), b.frequencies(POINTS)
    errs = {
        "energy": abs(a.metadata["energy_eV"] - b.metadata["energy_eV"]),
        "force": maximum(a.forces - b.forces),
        "ifc": err,
        "cell": maximum(ha - hb),
        "position": maximum(
            a.hessian(POINTS, gauge="position") - b.hessian(POINTS, gauge="position")
        ),
        "time_reversal": maximum(hb[-1] - hb[2].conj()),
        "reciprocal": maximum(hb[-2] - hb[2]),
        "asr": float(b.asr),
        "reciprocity": b.reciprocity,
        "nu2": maximum(va * abs(va) - vb * abs(vb)),
    }
    if extended:
        for gauge in ("cell", "position"):
            D = b.dynamical_matrix(POINTS, gauge=gauge)
            freq, vec = b.modes(POINTS, gauge=gauge)
            actual = D @ vec
            tau = b.crystal.positions @ np.linalg.inv(b.crystal.cell)
            shift = POINTS[-2] - POINTS[2]
            u = (
                np.repeat(np.exp(2j * np.pi * (tau @ shift)), 3)
                if gauge == "position"
                else np.ones(3 * n)
            )
            errs["dynamical_" + gauge] = maximum(D - a.dynamical_matrix(POINTS, gauge=gauge))
            errs["eigen_residual_" + gauge] = maximum(actual - vec * (freq * abs(freq))[:, None])
            errs["periodic_" + gauge] = maximum(D[-2] - u[:, None].conj() * D[2] * u[None, :])
            errs["time_reversal_" + gauge] = maximum(D[-1] - D[2].conj())
    detail = {
        "errors": errs,
        "blocks": total,
        "missing": disappeared,
        "extra": extra,
        "nu_THz": maximum(va - vb),
        "reverse_phase": maximum(ha - hb.conj()),
    }
    if (
        not np.all(np.isfinite(list(errs.values())))
        or max(errs.values()) >= 1e-8
        or not detail["nu_THz"] < 0.02
        or (mask and (disappeared or extra))
    ):
        raise ValueError(f"disagreement {detail}")
    return detail


def wrap_test(atoms, fc, backend):
    new = atoms.copy()
    shift = np.zeros((len(atoms), 3), dtype=int)
    shift[1] = [1, -1, 1]
    new.positions += shift @ atoms.cell.array
    moved = calculate(new, backend)
    expected = {(i, j, tuple(r + shift[i] - shift[j])): b for (i, j, r), b in blocks(fc).items()}
    pos = fc.hessian(WAVES, gauge="position") - moved.hessian(WAVES, gauge="position")
    return {
        "relabelled_blocks_eV_A2": block_error(expected, blocks(moved)),
        "position_gauge_eV_A2": maximum(pos),
    }
