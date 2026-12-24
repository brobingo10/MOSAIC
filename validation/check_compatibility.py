"""Rebuild matching v0.5.1 fixtures using content detection and automatic engines.

Each local checkpoint must match an exact reference digest committed with
the fixtures. No filenames, suffixes, or checkpoint-specific loader flags
are needed. Run in the relevant native environment.
"""

import argparse
import gc
import json
from pathlib import Path

from mosaic import calculate, identify, load_backend
from validation.benchmark_release import compare
from validation.replay_models import CASES, fixture, replay


def matching(path):
    info = identify(path)
    cases = {}
    for key in CASES:
        if key.endswith(".projections"):
            continue
        reference = fixture(key)
        meta = reference.metadata
        if meta["sha256"] != info["sha256"]:
            continue
        if meta["backend"] != "mosaic." + str(info["backend"]):
            raise ValueError(f"misidentified {key}, got {info}")
        selection = {
            k: meta[k]
            for k in ("head", "model_key", "modal", "species_map")
            if meta.get(k) is not None
        }
        group = json.dumps(selection, sort_keys=True)
        cases.setdefault(group, []).append((key, reference))
    if not cases:
        raise ValueError("no matching v0.5.1 references")
    return info, cases


def check(path, device):
    info, cases = matching(path)
    for selection, records in cases.items():
        backend = load_backend(
            checkpoint=path, device=device, sha256=info["sha256"], **json.loads(selection)
        )
        for key, reference in records:
            plan = backend.plan(reference.crystal)
            fc = calculate(reference.crystal, backend)
            if fc.metadata["engine"] != plan["engine"]:
                raise ValueError("dispatch changed between plan and build")
            errors = compare(reference, fc, "build")
            for name in (key, key + ".projections"):
                if name not in CASES:
                    continue
                actual = replay(name, fc)
                yield {
                    "case": name,
                    "device": device,
                    "sha256": info["sha256"],
                    "format": info["format"],
                    "engine": plan["engine"],
                    "derivative_batch": plan.get("derivative_batch"),
                    "blocks": actual["blocks"],
                    "resolved": actual["resolved"],
                    "vs_051": errors,
                    "vs_native": actual["max_abs"],
                }
        del backend
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for file in args.files:
        for record in check(file, args.device):
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
