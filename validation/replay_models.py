"""Replay the native derivative comparisons with NumPy alone."""

import argparse
import json
from pathlib import Path

import numpy as np

from mosaic import BACKENDS, IFCs
from mosaic._comparison import TOL, compare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation/results"
CASES = (
    "custom-mace",
    "custom-nequip",
    "custom-sevennet",
    "mace-mp-0-small-la",
    "mace-mh-1-omat-pbe-la",
    "mace-mh-1-matpes-r2scan-la",
    "mace-mh-0-omat-pbe-la",
    "mace-la",
    "mace-si",
    "mace-chain",
    "mace-dense",
    "mace-dense.projections",
    "tace-la",
    "tace-chain",
    "tace-si",
    "nequip-la",
    "nequip-chain",
    "nequip-si",
    "nequip-s-la",
    "nequip-s-chain",
    "nequip-s-si",
    "nequip-m-la",
    "nequip-m-chain",
    "nequip-m-si",
    "nequip-s-si.projections",
    "nequip-m-si.projections",
    "nequip-si.projections",
    "sevennet-omni-omat24-la",
    "sevennet-omni-i12-mpa-la",
    "sevennet-la",
    "sevennet-chain",
    "sevennet-si",
    "sevennet-si.projections",
    "sevennet-mf-pbe-la",
    "sevennet-mf-r2scan-la",
    "sevennet-may-la",
    "sevennet-l3i5-la",
)


def fixture(key):
    stem = key.removesuffix(".projections")
    backend, case = stem.rsplit("-", 1)
    path = (
        ROOT / f"examples/la.{backend}.ifc.npz"
        if case == "la" and backend in BACKENDS
        else RESULTS / f"{stem}.ifc.npz"
    )
    return IFCs.load(path)


def replay(key, fc=None):
    if fc is None:
        fc = fixture(key)
    if key.endswith(".projections"):
        from validation.check_projections import check

        stem = key.removesuffix(".projections")
        direct = RESULTS / f"{stem}.native.npz" if stem == "nequip-s-si" else None
        return check(fc, RESULTS / f"{key}.npz", direct_path=direct)
    with np.load(RESULTS / f"{key}.native.npz", allow_pickle=False) as f:
        for attr in ("positions", "cell", "numbers"):
            np.testing.assert_array_equal(getattr(fc.crystal, attr), f[attr])
        if fc.metadata["sha256"] != str(f["sha256"]):
            raise ValueError("different checkpoints")
        if "modal" in f and str(f["modal"]) != (fc.metadata.get("modal") or ""):
            raise ValueError("different SevenNet modalities")
        if "head" in f and str(f["head"]) != (fc.metadata.get("head") or ""):
            raise ValueError("different MACE heads")
        reference = float(f["energy"]), f["forces"], f["rows"]
        repeats = tuple(map(int, f["repeats"]))
        mapping = {(i, j, t): (x, y, z) for i, j, t, x, y, z in f["labels"].tolist()}
    if bool(mapping) != (
        key not in ("mace-dense", "tace-si", "nequip-m-si", "nequip-si", "sevennet-si")
    ):
        raise ValueError(f"unexpected image resolution for {key}")
    result = compare(fc, repeats, reference, mapping or None)
    if any(not np.isfinite(e) or e >= TOL for e in result["max_abs"].values()):
        raise ValueError(f"replay failed for {key}: {result}")
    return result


def summarize(results):
    """Count a model, selection and crystal once across complementary references."""
    summary = {}
    seen = {}
    for name, report in results.items():
        if not report["resolved"]:
            continue
        key = name.removesuffix(".projections")
        backend = key.removeprefix("custom-").split("-", 1)[0]
        record = summary.setdefault(
            backend, {"cases": 0, "blocks": 0, "max_image_error_eV_A2": 0.0}
        )
        record["max_image_error_eV_A2"] = max(
            record["max_image_error_eV_A2"], report["max_abs"]["image_blocks_eV_A2"]
        )
        if key in seen:
            if seen[key] != report["blocks"]:
                raise ValueError(f"block count changed between references for {key}")
            continue
        seen[key] = report["blocks"]
        record["cases"] += 1
        record["blocks"] += report["blocks"]
    return {
        "backends": summary,
        "reference_sets": len(results),
        "resolved_cases": len(seen),
        "ordered_blocks": sum(seen.values()),
        "max_image_error_eV_A2": max(r["max_image_error_eV_A2"] for r in summary.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", action="store_true", help="deduplicate and count resolved comparisons"
    )
    args = parser.parse_args()
    results = {key: replay(key) for key in CASES}
    output = (
        summarize(results)
        if args.summary
        else {key: report["max_abs"] for key, report in results.items()}
    )
    print(json.dumps(output, indent=2, allow_nan=False))
