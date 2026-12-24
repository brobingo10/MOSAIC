"""Alternating warm OMAT builds against an independently loaded v0.5.0 tag."""

import argparse
import os
import platform
from pathlib import Path
from statistics import median

import numpy as np
import torch

import mosaic
from mosaic._comparison import WAVES, maximum
from mosaic.mace import OMAT_MEDIUM
from validation.benchmark_release import compare, emit, measure, old_package, sha
from validation.check_models import geometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="clean v0.5.0 checkout or source distribution")
    p.add_argument("--warmups", type=int, default=3, help="builds per path before timing")
    p.add_argument("--case", choices=("chain", "la", "si", "dense"), default="la")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--memory",
        choices=("scalar", "batch", "omat"),
        help="measure a single engine in a fresh process",
    )
    args = p.parse_args()
    if args.warmups < 1:
        p.error("at least one warm-up is required")
    cuda = args.device == "cuda"
    if cuda and args.memory == "batch":
        p.error("v0.5.0 row batching is CPU only")
    if torch.get_num_threads() != 1:
        p.error("set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 for this comparison")
    old = old_package(args.reference, version="0.5.0")
    atoms = geometry("mace", args.case)[0]
    engines = {"scalar": (old, {})}
    if not cuda:
        engines["batch"] = (old, {"row_batch": 16})
    engines["omat"] = (mosaic, {"mace_fast": True})
    if args.memory:
        engines = {args.memory: engines[args.memory]}
    models = {}
    for name, (library, options) in engines.items():
        model = library.load_backend("mace", tile=64, device=args.device, **options)
        if model.sha256 != OMAT_MEDIUM:
            raise ValueError("requires the pinned MACE-OMAT-0-medium file")
        models[name] = model
    emit(
        record="workload",
        case=args.case,
        device=args.device,
        reference=old.__version__,
        candidate=mosaic.__version__,
        checkpoint=OMAT_MEDIUM,
        head=model.head,
        tile=64,
        dtype="float64",
        torch=torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        mode=args.memory or "paired",
        warmups=args.warmups,
        gpu=torch.cuda.get_device_name() if cuda else None,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        script=sha(Path(__file__)),
        source=sha(Path(mosaic.__file__).with_name("_omat.py")),
    )

    def run(name):
        fc = engines[name][0].calculate(atoms, models[name])
        if cuda:
            torch.cuda.synchronize()
        return fc

    names = list(engines)
    times = {name: [] for name in names}
    for trial in range(-args.warmups, 1 if args.memory else 5):
        values = {}
        for name in names[::-1] if trial % 2 else names:
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            fc, stats = measure(lambda name=name: run(name))
            if cuda:
                stats.update(
                    allocated=torch.cuda.max_memory_allocated(),
                    reserved=torch.cuda.max_memory_reserved(),
                )
            if name == "omat" and fc.metadata.get("mace_engine") != "omat":
                raise RuntimeError("unexpected fallback")
            if fc.metadata.get("row_batch") != engines[name][1].get("row_batch"):
                raise RuntimeError("unexpected row engine")
            if trial >= 0:
                times[name].append(stats["seconds"])
            emit(
                record="warmup" if trial < 0 else "timing",
                trial=trial,
                engine=name,
                blocks=sum(1 for _ in fc.iter_blocks()),
                **stats,
            )
            values[name] = fc
            del fc
        if not args.memory:
            for name in names[:-1]:
                previous, current = values[name], values["omat"]
                errors = compare(previous, current, "build")
                freq = maximum(previous.frequencies(WAVES) - current.frequencies(WAVES))
                if not freq < 0.02:
                    raise ValueError("signed frequencies disagree")
                emit(
                    record="check",
                    trial=trial,
                    reference=name,
                    errors=errors,
                    signed_frequency_error_THz=freq,
                )
                del previous, current
        del values
    if not args.memory:
        seconds = {name: median(samples) for name, samples in times.items()}
        emit(
            record="summary",
            seconds=seconds,
            speedup={name: seconds[name] / seconds["omat"] for name in names[:-1]},
        )


if __name__ == "__main__":
    main()
