"""Benchmark additional architectures against their stored numerical references.

There is no v0.5.1 adapter for these models. With --compare, measure a second
compatible differentiation engine on the same model, if desired.
"""

import argparse
import json
import os
import platform
from pathlib import Path

import torch

from mosaic import IFCs
from mosaic.backends import ENGINES
from validation.benchmark_compatibility import _run, measure
from validation.extended_models import ALL_CASES as CASES
from validation.extended_models import ROOT, backend, structure


def benchmark(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import mosaic

    device = torch.device(args.device)
    models = {}
    for engine in dict.fromkeys(("auto", *args.compare)):
        model, elapsed, _ = _run(
            lambda choice=engine: backend(
                args.model,
                args.device,
                engine=choice,
                checkpoint=args.checkpoint,
            ),
            device,
        )
        models[engine] = (mosaic, model, elapsed)
    for case in args.cases or CASES[args.model]:
        key = args.model + "-" + case
        ref = IFCs.load(args.directory / (key + ".ifc.npz"))
        _, stats, versions = measure(models, structure(case), device, args, reference=ref)
        yield {
            "case": key,
            "sha256": ref.metadata["sha256"],
            "model": ref.metadata["model"],
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(),
            "versions": versions,
            "warmup": args.warmup,
            "rounds": args.rounds,
            "plan": ref.metadata["plan"],
            "results": stats,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CASES)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cases", nargs="+", choices=("la", "dense", "sic", "chain"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--compare", nargs="+", choices=ENGINES[1:], default=[])
    args = parser.parse_args()
    if args.warmup < 0 or args.rounds < 1 or set(args.cases or []) - set(CASES[args.model]):
        parser.error("invalid benchmark settings for this model")
    for report in benchmark(args):
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
