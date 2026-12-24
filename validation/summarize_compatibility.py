"""Audit the recorded CPU and CUDA comparisons and recompute timing statistics.

This checks the published measurements. Use replay_models and extended_models
to recompute errors from raw numerical arrays without PyTorch.
"""

import argparse
import json
from math import isclose, isfinite

import numpy as np

from mosaic import IFCs
from mosaic._comparison import TOL
from validation import extended_models, replay_models
from validation.extended_models import ROOT

DEVICES = ("cpu", "cuda")
EXTRA = {f"{name}-{c}" for name, cases in extended_models.CASES.items() for c in cases}
WIDE = {f"{name}-{c}" for name, cases in extended_models.ALL_CASES.items() for c in cases} - EXTRA
BASE = {key.removesuffix(".projections") for key in replay_models.CASES}


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _errors(row, *groups):
    for group in groups:
        errors = row[group]
        _require(
            errors and all(0 <= x < TOL for x in errors.values()),
            f"{row['case']} failed {group} at {TOL}",
        )


def _by_device(rows, device, keys):
    records = {r["case"]: r for r in rows if r["device"] == device}
    _require(
        len(rows) == len(DEVICES) * len(keys) and records.keys() == set(keys),
        f"missing or duplicate {device} cases",
    )
    return records


def _reference_ids():
    ids = {k: replay_models.fixture(k).metadata["sha256"] for k in BASE}
    for k in EXTRA | WIDE:
        ids[k] = IFCs.load(ROOT / (k + ".ifc.npz")).metadata["sha256"]
    return ids


def _numerics(checks, ids, device):
    legacy = _by_device(checks["baseline"], device, replay_models.CASES)
    extra = _by_device(checks["additional"], device, EXTRA)
    dense = _by_device(checks["dense"], device, WIDE)
    products = _by_device(checks["products"], device, range(32))
    for key, row in (legacy | extra | dense).items():
        stem = key.removesuffix(".projections")
        _require(row["sha256"] == ids[stem], f"unmatched weights for {key}")
        if key in legacy:
            _errors(row, "vs_051", "vs_native")
        else:
            _errors(row, "max_abs")
    for row in products.values():
        _errors(row, "vs_grouped", "vs_native")
    resolved = replay_models.summarize(
        {k: dict(r, max_abs=r["vs_native"]) for k, r in legacy.items()}
    )
    controls = extra | dense
    return {
        "legacy_references": len(legacy),
        "legacy_resolved": resolved["resolved_cases"],
        "additional_resolved": len(extra),
        "dense_resolved": len(dense),
        "ordered_blocks": resolved["ordered_blocks"] + sum(r["blocks"] for r in controls.values()),
        "max_block_vs_051": max(r["vs_051"]["blocks"] for r in legacy.values()),
        "max_block_vs_native": max(
            resolved["max_image_error_eV_A2"],
            max(r["max_abs"]["image_blocks_eV_A2"] for r in controls.values()),
        ),
        "product_variants": len(products),
        "max_product_vs_native": max(
            r["vs_native"]["image_blocks_eV_A2"] for r in products.values()
        ),
    }


def _conversions(records, ids, device):
    exports = {row["portable_sha256"]: row for row in records["exports"]}
    _require(len(exports) == len(records["exports"]), "duplicate exports")
    for row in exports.values():
        _errors(row, "probes", "vs_native", "vs_native_ifcs")
        _require(row["source_sha256"] == ids[row["case"]], "unmatched export origin")
    keys = BASE | (EXTRA - {"graph-sic", "receiver-sic"})
    checked = _by_device(records["reloads"], device, keys)
    direct = set()
    for key, row in checked.items():
        _errors(row, "vs_reference")
        digest = row["portable_sha256"]
        _require(row["source_sha256"] == ids[key] == exports[digest]["source_sha256"], key)
        _require(row["minimal"] if device == "cpu" else row["repeat"] >= 3, key)
        if row["vs_portable_energy"] is not None:
            _errors(row, "vs_portable_energy")
            _require(exports[digest]["case"] == key, f"unexpected conversion case {key}")
            direct.add(digest)
    _require(direct == exports.keys(), f"missing direct {device} comparison")
    return {
        "exports": len(exports),
        "reload_cases": len(checked),
        "max_portable_block_vs_reference": max(
            r["vs_reference"]["blocks"] for r in checked.values()
        ),
    }


def _edge_checks(checks, conversions, device):
    """Check the final affine transport on the cases that used that engine."""
    expected = {
        (r["case"], False): r["sha256"]
        for r in checks["baseline"] + checks["dense"]
        if r["device"] == device
        and r["engine"] == "edge"
        and not r["case"].endswith(".projections")
    }
    expected.update(
        {
            (r["case"], True): r["portable_sha256"]
            for r in conversions["reloads"]
            if r["device"] == device and r["engine"] == "edge"
        }
    )
    rows = [r for r in checks["edge_regression"] if r["device"] == device]
    _require(len(rows) == len(expected), "incomplete affine regression")
    for row in rows:
        key = row["case"], row["implementation"] == "portable"
        _require(row["sha256"] == expected.pop(key, None), "affine regression identity")
        _require(row["tangent_layers"] > 0, "no affine tangent action")
        _errors(row, "max_abs")
    return {
        "final_edge_cases": len(rows),
        "max_edge_block_vs_reference": max(r["max_abs"]["blocks"] for r in rows),
    }


def _timings(row):
    values = {}
    for label, run in row["results"].items():
        _errors(dict(case=row["case"], **run), "max_abs")
        samples = run["samples_s"]
        _require(
            len(samples) == row["rounds"]
            and samples
            and all(isfinite(s) and s > 0 for s in samples),
            "invalid timing samples",
        )
        if row["device"] == "cuda":
            _require(run["peak_extra_cuda_bytes"] >= 0, "missing CUDA memory measurement")
        p25, p50, p75 = np.percentile(samples, (25, 50, 75))
        np.testing.assert_allclose(
            [p25, p50, p75],
            [run["quartiles_s"][0], run["median_s"], run["quartiles_s"][1]],
            rtol=1e-12,
            atol=0,
        )
        values[label] = float(p50)
    baseline = [t for k, t in values.items() if k.startswith("0.5.1-")]
    if baseline:
        ratio = min(baseline) / values["auto"]
        _require(isclose(ratio, row["speedup_vs_fastest_051"]), "inconsistent speed ratio")
    return values


def summarize(*, table=False):
    """Verify measurement coverage, identities, error bounds and medians."""
    ids = _reference_ids()
    checks, conversions, timings = (
        json.loads((ROOT / (name + ".json")).read_text())
        for name in ("checks", "conversions", "benchmarks")
    )
    result = {}
    # The paired study used 16 CPU and 14 GPU cases. The standalone
    # timing series covers the four dense Si controls on CUDA only.
    core = {
        "mace-la",
        "mace-dense",
        "mace-mp-0-small-la",
        "mace-mh-0-omat-pbe-la",
        "mace-mh-1-omat-pbe-la",
        "nequip-s-la",
        "nequip-s-si",
        "nequip-s-chain",
        "nequip-m-la",
        "nequip-la",
        "sevennet-la",
        "sevennet-chain",
        "tace-la",
        "tace-chain",
    }
    _require(len(timings["paired"]) == 2 * len(core) + 2, "unexpected paired trial count")
    _require(len(timings["additional"]) == len(WIDE), "unexpected dense trial count")
    for dev in DEVICES:
        counts = _numerics(checks, ids, dev)
        counts.update(_conversions(conversions, ids, dev))
        counts.update(_edge_checks(checks, conversions, dev))
        extra = [r for r in timings["additional"] if r["device"] == dev]
        wanted = core | ({"mace-si", "sevennet-si"} if dev == "cpu" else set())
        _require(
            {r["case"] for r in extra} == (WIDE if dev == "cuda" else set()),
            "unmatched dense trial",
        )
        paired = [r for r in timings["paired"] if r["device"] == dev]
        _require({r["fixture"] for r in paired} == wanted, "unmatched paired trial")
        labels = set()
        for row in [*paired, *extra]:
            baseline = "speedup_vs_fastest_051" in row
            name = row["fixture"] if baseline else row["case"]
            _require(row["sha256"] == ids[name], f"wrong weights for {name}")
            _require((baseline, name) not in labels, f"duplicate benchmark {name}")
            labels.add((baseline, name))
            seconds = _timings(row)
            _require(baseline == any(k.startswith("0.5.1-") for k in seconds), name)
            if table:
                details = " ".join(f"{k}={v * 1000:.3f}" for k, v in seconds.items())
                print(dev, name, row["results"]["auto"]["engine"], details)
        counts.update(paired_timings=len(paired), additional_timings=len(extra))
        result[dev] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true", help="also print medians in ms")
    print(json.dumps(summarize(table=parser.parse_args().table), indent=2, allow_nan=False))
