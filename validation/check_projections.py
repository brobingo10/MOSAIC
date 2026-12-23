"""Validate individual Si image blocks using skew native supercells."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from mosaic import IFCs
from mosaic._comparison import TOL, compare_planes, maximum, normals, reconstruct
from validation.check_models import geometry
from validation.projections import measure


def check(fc, path, *, direct_path=None):
    """Also compare every raw plane sum before the linear reconstruction."""
    with np.load(path, allow_pickle=False) as data:
        for key in ("positions", "numbers", "cell"):
            np.testing.assert_array_equal(getattr(fc.crystal, key), data[key])
        if str(data["sha256"]) != fc.metadata["sha256"]:
            raise ValueError("different checkpoints")
        energy, forces, measurements = data["energy"], data["forces"], data["rows"]
        p = measurements.shape[3]
        directions = normals(p)
        np.testing.assert_array_equal(directions, data["directions"])
        mapping = {(i, j, t): (x, y, z) for i, j, t, x, y, z in data["labels"].tolist()}

    rows = reconstruct(measurements)
    result = compare_planes(fc, energy, forces, measurements, rows, mapping)
    errors = result["max_abs"]
    if direct_path is not None:
        with np.load(direct_path, allow_pickle=False) as direct:
            np.testing.assert_array_equal(direct["repeats"], [p, p, p])
            errors["reconstruction_vs_direct_eV_A2"] = maximum(rows - direct["rows"])
    if any(not np.isfinite(e) or e >= TOL for e in errors.values()):
        raise ValueError(f"skew-cell reference disagreement {errors}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ifc", type=Path, help="Si table from check_models (dense for MACE, expanded otherwise)"
    )
    parser.add_argument("measurements", type=Path, help="file for the native plane sums")
    parser.add_argument("--backend", choices=("mace", "nequip", "sevennet"), default="nequip")
    parser.add_argument("--checkpoint")
    parser.add_argument("--direct", type=Path, help="direct 5 × 5 × 5 reference for OAM-S")
    parser.add_argument("--replay", action="store_true", help="read existing measurements")
    args = parser.parse_args()
    if not args.replay:
        args.checkpoint = args.checkpoint or os.environ.get(args.backend.upper() + "_CHECKPOINT")
        if args.measurements.exists() or not args.checkpoint:
            parser.error("provide a checkpoint and a new path for native measurements")
        atoms, _, _ = geometry(args.backend, "dense" if args.backend == "mace" else "si")
        measure(args.backend, args.checkpoint, atoms, args.measurements)
    result = check(IFCs.load(args.ifc), args.measurements, direct_path=args.direct)
    print(json.dumps(result, indent=2, allow_nan=False))
