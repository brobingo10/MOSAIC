"""Qualify the optional OMAT path against native total-energy derivatives."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase import Atoms

from mosaic import IFCs, calculate, load_backend
from mosaic._comparison import TOL, WAVES, blocks, compare, maximum
from mosaic._native import labels
from validation.check_models import geometry, wrap_test
from validation.check_projections import check as check_planes
from validation.reference import direct, load_native

RESULTS = Path(__file__).resolve().parent / "results"


def fixture(case):
    if case == "ragged":
        atoms = Atoms(
            "CuSiAl",
            positions=[[0, 0, 0], [2.4, 0.15, 0.08], [5.1, 0.45, -0.19]],
            cell=[10.2, 13, 14],
            pbc=True,
        )
        return atoms, (11, 1, 1)
    return geometry("mace", case, depth=2)[:2]


def qualify(case, backend, native):
    atoms, repeats = fixture(case)
    fc = calculate(atoms, backend)
    if fc.metadata.get("mace_engine") != "omat":
        raise ValueError("fast path did not run")
    if case == "dense":
        result = check_planes(fc, RESULTS / "mace-dense.projections.npz")
        source = "archived native skew planes"
    else:
        mapping = labels(atoms, 6.0, 2, repeats)
        if case == "si":
            with np.load(RESULTS / "mace-si.native.npz", allow_pickle=False) as x:
                if str(x["sha256"]) != backend.sha256:
                    raise ValueError("Si reference checkpoint changed")
                for key in ("cell", "positions", "numbers"):
                    np.testing.assert_array_equal(getattr(fc.crystal, key), x[key])
                np.testing.assert_array_equal(x["repeats"], repeats)
                ref = float(x["energy"]), x["forces"], x["rows"]
            source = "archived native direct"
        else:
            ref = direct("mace", native, atoms, repeats, head="default")
            source = "fresh native direct CPU"
        result = compare(fc, repeats, ref, mapping)
        if case == "la":
            with np.load(RESULTS / "mace-la.native.npz", allow_pickle=False) as saved:
                result["max_abs"]["fresh_vs_saved_rows_eV_A2"] = maximum(ref[2] - saved["rows"])
    if not result["resolved"] or result["missing_nonzero"] or result["outside_support"]:
        raise ValueError("incomplete native image comparison")
    errors = result["max_abs"]
    if len(atoms) > 1:
        errors.update(wrap_test(atoms, fc, backend))
    if case != "ragged":
        path = (
            RESULTS.parents[1] / "examples/la.mace.ifc.npz"
            if case == "la"
            else RESULTS / f"mace-{case}.ifc.npz"
        )
        saved = IFCs.load(path)
        if blocks(saved).keys() != blocks(fc).keys() or saved.metadata["sha256"] != backend.sha256:
            raise ValueError("stored nonzero set or model changed")
        np.testing.assert_array_equal(saved.R, fc.R)
        errors["stored_blocks_eV_A2"] = maximum(saved.B - fc.B)
        result["signed_frequency_error_THz"] = maximum(
            saved.frequencies(WAVES) - fc.frequencies(WAVES)
        )
        if not result["signed_frequency_error_THz"] < 0.02:
            raise ValueError("signed frequency disagreement")
    if any(not np.isfinite(e) or e >= TOL for e in errors.values()):
        raise ValueError(errors)
    with TemporaryDirectory() as tmp:
        archive = Path(tmp) / "fc.npz"
        fc.save(archive)
        loaded = IFCs.load(archive)
        for key in ("R", "B", "forces"):
            np.testing.assert_array_equal(getattr(loaded, key), getattr(fc, key))
        if loaded.metadata != fc.metadata:
            raise ValueError("archive metadata changed")
    return dict(
        case=case,
        native=source,
        device=str(backend.device),
        sha256=backend.sha256,
        tile=backend.tile,
        engine=fc.metadata["mace_engine"],
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tile", type=int, default=64)
    args = parser.parse_args()
    backend = load_backend("mace", device=args.device, tile=args.tile, mace_fast=True)
    native = load_native("mace", os.environ["MACE_CHECKPOINT"])
    for case in ("chain", "la", "ragged", "si", "dense"):
        print(json.dumps(qualify(case, backend, native), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
