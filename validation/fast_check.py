"""Fresh CPU construction against independent archived native derivatives."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from mosaic import IFCs, calculate, load_backend
from mosaic._comparison import TOL, WAVES, block_error, blocks, compare, maximum
from validation.check_models import geometry, wrap_test
from validation.check_projections import check as check_planes

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "validation" / "results"


def check(backend, case, checkpoint, *, batch, tile, tace_planes=None):
    key = ("nequip-s" if backend == "nequip" else backend) + "-" + case
    native = FIXTURES / f"{key}.native.npz"
    stored = FIXTURES / f"{key}.ifc.npz"
    if not stored.exists() and case == "la":
        stored = ROOT / f"examples/la.{backend}.ifc.npz"
    baseline = IFCs.load(stored)
    with open(checkpoint, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != baseline.metadata["sha256"]:
        raise ValueError("fixture requires the documented checkpoint")
    options = {} if backend == "tace" else {"row_batch": batch}
    model = load_backend(backend, checkpoint, tile=tile, **options)
    atoms, _, _ = geometry(backend, case, depth=baseline.metadata.get("layers", 2))
    fc = calculate(atoms, model)
    if fc.metadata.get("row_batch") != options.get("row_batch"):
        raise ValueError("requested engine did not run")
    with np.load(native, allow_pickle=False) as x:
        for name in ("cell", "positions", "numbers"):
            np.testing.assert_array_equal(getattr(fc.crystal, name), x[name])
        if str(x["sha256"]) != sha:
            raise ValueError("native control digest mismatch")
        ref = float(x["energy"]), x["forces"], x["rows"]
        mapping = {(i, j, t): (a, b, c) for i, j, t, a, b, c in x["labels"].tolist()}
        result = compare(fc, tuple(map(int, x["repeats"])), ref, mapping or None)
    errors = result["max_abs"]
    if not result["resolved"]:
        path = tace_planes if backend == "tace" else FIXTURES / f"{key}.projections.npz"
        if path:
            planes = check_planes(fc, path)
            errors.update({"planes_" + k: v for k, v in planes["max_abs"].items()})
            result["plane_resolution"] = planes["resolved"]
            result["plane_missing"] = planes["missing_nonzero"]
            result["plane_extra"] = planes["outside_support"]
        else:
            result["plane_resolution"] = False
    actual, old = blocks(fc), blocks(baseline)
    if actual.keys() != old.keys():
        raise ValueError("nonzero block sets differ from stored IFCs")
    errors.update(
        old_blocks_eV_A2=block_error(actual, old),
        old_waves_eV_A2=maximum(fc.hessian(WAVES) - baseline.hessian(WAVES)),
    )
    if len(atoms) > 1:
        errors.update(wrap_test(atoms, fc, model))
    if not all(np.isfinite(value) and value < TOL for value in errors.values()):
        raise ValueError(result)
    result.update(key=key, sha256=sha, tile=tile, row_batch=options.get("row_batch"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["mace", "nequip", "sevennet", "tace"])
    parser.add_argument(
        "--cases", nargs="+", default=["chain", "la", "si"], choices=["chain", "la", "si"]
    )
    parser.add_argument(
        "--batch", type=int, default=16, help="generic CPU row batch, unused for TACE"
    )
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument(
        "--tace-planes", type=Path, help="optional extra plane reference for TACE Si"
    )
    args = parser.parse_args()
    for case in args.cases:
        result = check(
            args.backend,
            case,
            os.environ[args.backend.upper() + "_CHECKPOINT"],
            batch=args.batch,
            tile=args.tile,
            tace_planes=args.tace_planes,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
