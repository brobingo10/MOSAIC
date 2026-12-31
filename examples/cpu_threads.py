"""Check automatic CPU selection and time full builds on a loaded model.

Run from a checkout in the model's own environment, for example

    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m examples.cpu_threads cell.extxyz model.model

Use a checkpoint you trust. The optional --validate check differentiates
the upstream energy and can take much more memory and time than the build.
"""

import argparse
import json
from statistics import median
from time import perf_counter

import torch
from ase.io import read

import mosaic
from mosaic.models import execution_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structure")
    parser.add_argument("checkpoint")
    parser.add_argument("--sha256")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    threads = torch.get_num_threads()
    atoms = read(args.structure)
    model = mosaic.load_backend(checkpoint=args.checkpoint, sha256=args.sha256, device="cpu")
    plan = execution_report(mosaic.plan(atoms, model))
    times = []
    # One warm-up build. Loading, structure I/O and validation stay outside the timer.
    for iteration in range(args.repeats + 1):
        start = perf_counter()
        fc = mosaic.calculate(atoms, model)
        elapsed = perf_counter() - start
        if iteration:
            times.append(elapsed * 1000)
        if torch.get_num_threads() != threads:
            raise RuntimeError("the CPU thread count changed during the benchmark")
        if iteration != args.repeats:
            del fc

    report = execution_report(fc)
    result = {
        "torch_threads": threads,
        "planned_engine": plan["planned_engine"],
        "actual_engine": report["actual_engine"],
        "optimization": report.get("optimization"),
        "native_threads": report.get("native_threads"),
        "fallback": report.get("fallback_reason"),
        "median_ms": median(times),
        "trials_ms": times,
    }
    if args.validate:
        result["max_abs"] = mosaic.validate(fc, model)["max_abs"]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
