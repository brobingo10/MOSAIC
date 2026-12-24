"""Time automatic dispatch against an independently verified v0.5.1 tree.

Each round builds complete IFC tables for the same weights and structure.
Rotate and reverse the execution order. Check every table outside the timed
interval. Diagnostic cold loads share imports and are not speed comparisons.
"""

import argparse
import gc
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import mosaic
from mosaic._comparison import TOL, WAVES, maximum
from validation.benchmark_release import compare, old_package
from validation.check_models import geometry


def _compare(reference, current, portable):
    if portable:
        origin = current.metadata["origin"]
        if origin["sha256"] != reference.metadata["sha256"]:
            raise ValueError("portable file came from different weights")
        # The container has its own identity. The shared v0.5.1 checker
        # checks the original model's digest.
        from dataclasses import replace

        current = replace(current, metadata=dict(current.metadata, sha256=origin["sha256"]))
    delta = compare(reference, current, "build")
    delta["position_gauge"] = maximum(
        current.hessian(WAVES, gauge="position") - reference.hessian(WAVES, gauge="position")
    )
    a, b = reference.frequencies(WAVES), current.frequencies(WAVES)
    delta["signed_squared_THz2"] = maximum(a * abs(a) - b * abs(b))
    if not all(np.isfinite(v) and v < TOL for v in delta.values()):
        raise ValueError(delta)
    return delta


def _run(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    start = perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    extra = torch.cuda.max_memory_allocated(device) - base if device.type == "cuda" else None
    return out, elapsed, extra


def _models(args, previous, device):
    info = mosaic.identify(args.checkpoint)
    name = info["backend"]
    if name not in previous.BACKENDS:
        raise ValueError("choose a checkpoint supported by v0.5.1")
    options = {"device": str(device)}
    for key in ("head", "modal", "species_map", "model_key", "sha256"):
        v = getattr(args, key)
        if v is not None:
            options[key] = v
    if name == "tace":
        options.pop("sha256", None)
    variants = {}
    if not args.skip_default:
        variants["0.5.1-default"] = {}
    if name != "tace" and device.type == "cpu":
        variants["0.5.1-batch16"] = {"row_batch": 16}
    if info["known_model"] == "MACE-OMAT-0-medium":
        variants["0.5.1-omat"] = {"mace_fast": True}
    if not variants:
        raise ValueError("at least one baseline must run")

    models = {}
    for label, extra in variants.items():
        model, elapsed, _ = _run(
            lambda opts=extra: previous.load_backend(name, args.checkpoint, **options, **opts),
            device,
        )
        models[label] = (previous, model, elapsed)
    model, elapsed, _ = _run(
        lambda: mosaic.load_backend(checkpoint=args.checkpoint, **options), device
    )
    models["auto"] = (mosaic, model, elapsed)
    if args.portable is not None:
        model, elapsed, _ = _run(
            lambda: mosaic.load_backend(
                checkpoint=args.portable, sha256=args.portable_sha256, device=device
            ),
            device,
        )
        models["portable"] = (mosaic, model, elapsed)
    return models


def _order(labels, i):
    start = (i // 2) % len(labels)
    current = labels[start:] + labels[:start]
    return list(reversed(current)) if i % 2 else current


def measure(models, atoms, device, args, reference=None):
    """Time complete builds, checking every result against one fixed reference."""
    labels = list(models)
    stats = {}
    for label, (package, model, load) in models.items():
        gc.collect()
        fc, first, _ = _run(lambda p=package, m=model: p.calculate(atoms, m), device)
        if reference is None:
            reference = fc
        delta = _compare(reference, fc, label == "portable")
        if label == "auto":
            versions = fc.metadata["versions"]
        stats[label] = {
            "engine": fc.metadata.get("engine", fc.metadata.get("mace_engine")),
            "batch": fc.metadata.get("derivative_batch", fc.metadata.get("row_batch")),
            "policy": {
                k: fc.metadata[k]
                for k in (
                    "engine_reason",
                    "row_engine",
                    "graph_nodes",
                    "graph_edges",
                    "energy_roots",
                    "receiver_group",
                    "feature_batch",
                )
                if k in fc.metadata
            },
            "load_s": load,
            "first_s": first,
            "samples_s": [],
            "max_abs": delta,
        }
    for i in range(args.warmup + args.rounds):
        for label in _order(labels, i):
            package, model, _ = models[label]
            fc, elapsed, memory = _run(lambda p=package, m=model: p.calculate(atoms, m), device)
            delta = _compare(reference, fc, label == "portable")
            rec = stats[label]
            rec["max_abs"] = {k: max(rec["max_abs"][k], v) for k, v in delta.items()}
            if i >= args.warmup:
                rec["samples_s"].append(elapsed)
                if memory is not None:
                    rec["peak_extra_cuda_bytes"] = max(rec.get("peak_extra_cuda_bytes", 0), memory)
    for rec in stats.values():
        rec["median_s"] = float(np.median(rec["samples_s"]))
        rec["quartiles_s"] = np.percentile(rec["samples_s"], [25, 75]).tolist()
    return reference, stats, versions


def benchmark(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    previous = old_package(args.baseline, version="0.5.1")
    device = torch.device(args.device)
    models = _models(args, previous, device)
    backend = models["auto"][1]
    for case in args.cases:
        if case == "file":
            from ase.io import read

            atoms = read(args.structure)
        else:
            atoms = geometry("mace", case)[0]
        reference, stats, versions = measure(models, atoms, device, args)
        fastest = min(v["median_s"] for k, v in stats.items() if k.startswith("0.5.1"))
        yield {
            "backend": backend.name,
            "format": mosaic.identify(args.checkpoint)["format"],
            "model": backend.describe()["model"],
            "sha256": backend.sha256,
            "case": case,
            "selection": {
                k: v
                for k, v in backend.describe().items()
                if k in ("head", "modal", "model_key", "species_map")
                and v
                and (k != "species_map" or args.species_map)
            },
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(),
            "versions": versions,
            "torch": torch.__version__,
            "warmup": args.warmup,
            "rounds": args.rounds,
            "plan": reference.metadata["plan"],
            "results": stats,
            "speedup_vs_fastest_051": fastest / stats["auto"]["median_s"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="extracted, unmodified v0.5.1 archive")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--portable", type=Path)
    parser.add_argument("--portable-sha256")
    parser.add_argument("--sha256", help="authorize an exact additional checkpoint")
    parser.add_argument("--head")
    parser.add_argument("--modal")
    parser.add_argument("--species-map", type=json.loads)
    parser.add_argument("--model-key")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--cases", choices=("la", "si", "chain", "dense", "file"), nargs="+", default=["la"]
    )
    parser.add_argument("--structure", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--skip-default", action="store_true", help="compare only tuned baselines")
    args = parser.parse_args()
    if args.warmup < 0 or args.rounds < 1 or ("file" in args.cases and not args.structure):
        parser.error("provide valid benchmark settings and --structure for case file")
    for report in benchmark(args):
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
