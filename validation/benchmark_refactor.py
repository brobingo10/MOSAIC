"""Compare warm IFC builds in separate Linux processes using the same checkpoint."""

import argparse
import json
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

import mosaic
from validation.benchmark_compatibility import _compare
from validation.check_models import geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--case", choices=("chain", "si", "dense", "la"), default="si")
    parser.add_argument("--engine", default="auto")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    backend = mosaic.load_backend(
        checkpoint=args.checkpoint, device=args.device, engine=args.engine, sha256=args.sha256
    )
    # The chain geometry is independent of the model-specific validation repeat.
    family = "mace" if args.case == "chain" else backend.name
    atoms = geometry(family, args.case)[0]
    plan = mosaic.plan(atoms, backend)
    cuda = args.device == "cuda"
    reference = args.reference / "ifc.npz" if args.reference else args.output / "ifc.npz"
    if args.reference:
        expected = json.loads((args.reference / "result.json").read_text())
        if expected["plan"] != json.loads(json.dumps(plan)):
            raise ValueError("support, architecture or strategy changed")
    times, peaks, errors = [], [], {}
    for i in range(7):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        fc = mosaic.calculate(atoms, backend)
        if cuda:
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if i >= 2:
            times.append(elapsed)
            if cuda:
                peaks.append(torch.cuda.max_memory_allocated())
        if i == 0:
            fc.save(args.output / "ifc.npz")
            baseline = mosaic.IFCs.load(reference)
        if dict(baseline.metadata, energy_eV=None) != dict(fc.metadata, energy_eV=None):
            raise ValueError("build metadata changed")
        for key, value in _compare(baseline, fc, False).items():
            errors[key] = max(errors.get(key, 0), float(value))
        del fc
    report = {
        "plan": plan,
        "source": mosaic.__file__,
        "seconds": times,
        "median_s": median(times),
        "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_cuda_bytes": max(peaks, default=None),
        "max_abs": errors,
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output, report["median_s"], errors)


if __name__ == "__main__":
    main()
