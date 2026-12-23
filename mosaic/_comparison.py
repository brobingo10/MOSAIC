"""NumPy-only comparison of ordered IFCs with full native energy derivatives."""

import numpy as np

TOL = 1.0e-8
WAVES = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0e-9, -3.0e-10, 7.0e-10],
        [np.sqrt(2) / 7, -np.pi / 13, 0.31687],
        [-0.09, 0.17, 0.51],
        [0.0, 0.375, 0.3125],
    ]
)


def maximum(x):
    return float(np.max(np.abs(x), initial=0.0))


def blocks(fc):
    return {(i, j, r): b for i, j, r, b in fc.iter_blocks()}


def block_error(a, b):
    return max(
        (maximum(np.asarray(a.get(k, 0)) - b.get(k, 0)) for k in a.keys() | b.keys()), default=0.0
    )


def resolve(rows, mapping):
    """Only use after checking the independent support is injective modulo repeats."""
    n, _, cells, _, _ = rows.shape
    result = {}
    unused = 0.0
    for i, j, t in np.ndindex(n, n, cells):
        b = rows[i, :, t, j, :]
        if (i, j, t) in mapping:
            result[i, j, mapping[i, j, t]] = b
        else:
            unused = max(unused, maximum(b))
    return result, unused


def fourier(ref, n, waves):
    h = np.zeros((len(waves), 3 * n, 3 * n), complex)
    for (i, j, r), value in ref.items():
        phase = np.exp(2j * np.pi * (waves @ r))
        h[:, 3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += phase[:, None, None] * value
    return h


def compare(fc, repeats, reference, mapping=None, *, controls=True):
    energy, forces, rows = reference
    n = len(fc.crystal)
    got = blocks(fc)
    errors = {
        "energy_eV": abs(energy - fc.metadata["energy_eV"]),
        "force_eV_A": maximum(forces - fc.forces),
        "asr_eV_A2": fc.asr,
        "reciprocity_eV_A2": fc.reciprocity,
    }
    folded = np.zeros_like(rows)
    for (i, j, r), value in got.items():
        t = np.ravel_multi_index(np.mod(r, repeats), repeats)
        folded[i, :, t, j, :] += value
    errors["folded_rows_eV_A2"] = maximum(folded - rows)

    offsets = np.indices(repeats).reshape(3, -1).T
    q = offsets / repeats
    # The inverse FFT uses the positive phase. Batch the independent IFC
    # evaluation so even large 3D references avoid a quadratic phase array.
    field = rows.reshape(3 * n, *repeats, 3 * n)
    h = np.fft.ifftn(field, axes=(1, 2, 3), norm="forward")
    h = h.reshape(3 * n, len(q), 3 * n).swapaxes(0, 1)
    errors["commensurate_eV_A2"] = max(
        maximum(fc.hessian(q[i : i + 64]) - h[i : i + 64]) for i in range(0, len(q), 64)
    )
    result = {
        "reference_atoms": len(q) * n,
        "repeats": repeats,
        "central_rows": 3 * n,
        "commensurate_waves": len(q),
        "blocks": len(got),
        "translations": len(fc.R),
        "resolved": mapping is not None,
        "max_abs": errors,
    }
    if mapping is not None:
        ref, unused = resolve(rows, mapping)
        errors["unused_slots_eV_A2"] = unused
        errors["image_blocks_eV_A2"] = block_error(ref, got)
        missing = sum(
            maximum(b) > (0.0 if controls else TOL) and k not in got for k, b in ref.items()
        )
        result.update(
            candidates=len(mapping),
            slots=n * n * len(q),
            missing_nonzero=missing,
            outside_support=len(got.keys() - ref.keys()),
        )
        if missing or result["outside_support"]:
            raise ValueError("missing or spurious labelled blocks")
        q = WAVES
        h = fourier(ref, n, q)
        delta = np.abs(h - fc.hessian(q))
        errors["arbitrary_q_eV_A2"] = maximum(delta)
        result["waves"] = [
            {"q": point.tolist(), "error_eV_A2": maximum(d)}
            for point, d in zip(q, delta, strict=True)
        ]
        result["gamma_only_error_eV_A2"] = maximum(h - h[0])
        if controls and result["gamma_only_error_eV_A2"] < 1e-5:
            raise ValueError("insensitive Gamma-only control")

    errors["reciprocal_shift_eV_A2"] = maximum(fc.hessian(q + [1.0, -2.0, 1.0]) - h)
    errors["hermiticity_eV_A2"] = maximum(h - h.conj().swapaxes(-1, -2))
    result["reversed_phase_error_eV_A2"] = maximum(h - fc.hessian(-q))
    if controls and n > 1 and result["reversed_phase_error_eV_A2"] < 1.0e-5:
        raise ValueError("insensitive phase-sign control")
    # Check mode eigenpairs against independent matrices, including mass units.
    m = np.repeat(fc.crystal.masses, 3)
    d = 15.633302**2 * h / np.sqrt(m[None, :] * m[:, None])
    nu, v = fc.modes(q)
    errors["mode_residual_THz2"] = maximum(d @ v - v * (nu * abs(nu))[:, None])
    return result


def normals(p):
    """One representative per line in three dimensions over the integers mod p."""
    if p < 2 or any(p % k == 0 for k in range(2, int(p**0.5) + 1)):
        raise ValueError("period must be prime")
    return np.array(
        [(1, i, j) for i in range(p) for j in range(p)]
        + [(0, 1, j) for j in range(p)]
        + [(0, 0, 1)]
    )


def reconstruct(rows):
    """Return all Cartesian rows in the equivalent p × p × p periodic repeat."""
    # Move the residue index first within each measurement.
    data = np.moveaxis(rows, 3, 1)
    p = data.shape[1]
    directions = normals(p)
    if data.shape[0] != len(directions):
        raise ValueError("incomplete set of periodic repeats")
    offsets = np.indices((p, p, p)).reshape(3, -1).T
    total = data.sum(axis=1).mean(axis=0)
    result = np.zeros((len(offsets), *data.shape[2:]))
    for normal, measured in zip(directions, data, strict=True):
        result += measured[(offsets @ normal) % p]
    result = (result - (p + 1) * total) / p**2
    return np.moveaxis(result, 0, 2)


def compare_planes(fc, energy, forces, measurements, rows, mapping, *, controls=True):
    """Compare each measured plane on top of the reconstructed image checks."""
    p = measurements.shape[3]
    directions = normals(p)
    n = len(fc.crystal)
    ref = float(energy.mean()), forces.mean(axis=0), rows
    result = compare(fc, (p, p, p), ref, mapping, controls=controls)
    result["effective_repeats"] = result.pop("repeats")
    result["reference_atoms"] = p * n
    result["native_supercells"] = len(directions)
    result["model"] = fc.metadata["model"]
    errors = result["max_abs"]
    errors["all_energies_eV"] = maximum(energy - fc.metadata["energy_eV"])
    errors["all_forces_eV_A"] = maximum(forces - fc.forces)
    projected = np.zeros((p, 3 * n, 3 * n))
    raw = np.moveaxis(measurements, 3, 1).reshape(len(directions), *projected.shape)
    differences = []
    for normal, observed in zip(directions, raw, strict=True):
        projected.fill(0)
        np.add.at(projected, (fc.R @ normal) % p, fc.B)
        differences.append(maximum(projected - observed))
    errors["all_plane_sums_eV_A2"] = maximum(differences)
    return result
