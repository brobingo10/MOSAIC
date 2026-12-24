"""Paired CPU benchmark against an extracted, verified v0.4.0 source tree."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

import mosaic
from mosaic._comparison import TOL, WAVES, maximum
from validation.check_models import geometry


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def old_package(root, *, version="0.4.0"):
    digests = {
        "0.5.1": "00998f5cca7428caa5024cd259f943bd119370129074a50a5fd9f3e5bbee23e4",
        "0.4.0": "db421216c37473b43d61594dad9d0733d56da128830c86a980f57f256669799d",
        "0.5.0": "47bf2cf3ad59b31e8c4d2b237d0ce2785c6e7f44acf8bcd998a8ec645fd5ebd2",
    }
    manifest = root / "SHA256SUMS"
    if sha(manifest) != digests[version]:
        raise ValueError(f"expected the v{version} source manifest")
    for line in manifest.read_text().splitlines():
        h, filename = line.split("  ", 1)
        if sha(root / filename) != h:
            raise ValueError(filename)
    spec = importlib.util.spec_from_file_location("mosaic_previous", root / "mosaic/__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def proc():
    path = Path("/proc/self/status")
    if not path.exists():
        return {}
    return {
        k: 1024 * int(v.split()[0])
        for k, v in (row.split(":", 1) for row in path.read_text().splitlines())
        if k in ("VmRSS", "VmHWM")
    }


def measure(fn):
    gc.collect()
    start = proc().get("VmRSS")
    try:
        Path("/proc/self/clear_refs").write_text("5\n")
        reset = True
    except OSError:
        reset = False
    t = time.perf_counter_ns()
    val = fn()
    elapsed = (time.perf_counter_ns() - t) * 1e-9
    end = proc()
    return val, {
        "seconds": elapsed,
        "start_rss": start,
        "peak_rss": end.get("VmHWM"),
        "hwm_reset": reset,
    }


def compare(a, b, kind):
    if kind == "build":
        np.testing.assert_array_equal(a.R, b.R)
        np.testing.assert_array_equal(occupancy(a), occupancy(b))
        if a.metadata["sha256"] != b.metadata["sha256"]:
            raise ValueError("weights changed")
        errors = {
            "blocks": maximum(a.B - b.B),
            "forces": maximum(a.forces - b.forces),
            "energy": abs(a.metadata["energy_eV"] - b.metadata["energy_eV"]),
            "waves": maximum(a.hessian(WAVES) - b.hessian(WAVES)),
            "acoustic": b.asr,
            "reciprocity": b.reciprocity,
        }
    else:
        if a.shape != b.shape:
            raise ValueError("output shape changed")
        errors = {kind: maximum(a - b)}
    if any(
        not np.isfinite(x) or x >= (0.02 if kind == "frequencies" else TOL) for x in errors.values()
    ):
        raise ValueError(errors)
    return errors


def occupancy(fc):
    n = len(fc.crystal)
    return np.any(fc.B.reshape(-1, n, 3, n, 3) != 0, axis=(2, 4))


def paired(kind, functions, trials):
    labels = list(functions)
    for trial in range(-1, trials):
        values = {}
        for position, name in enumerate(labels if trial % 2 == 0 else labels[::-1]):
            value, stats = measure(functions[name])
            values[name] = value
            del value
            emit(
                record="warmup" if trial < 0 else "timing",
                kind=kind,
                method=name,
                trial=trial,
                position=position,
                **stats,
            )
        errors = compare(values[labels[0]], values[labels[1]], kind)
        emit(record="check", kind=kind, trial=trial, errors=errors)
        del values
    if kind != "build":
        for name, call in functions.items():
            gc.collect()
            tracemalloc.start()
            value = call()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            emit(
                record="traced", method=name, kind=kind, peak_bytes=peak, output_bytes=value.nbytes
            )
            del value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--backend", choices=["mace", "nequip", "sevennet"])
    target.add_argument("--ifc", type=Path)
    p.add_argument("--case", choices=["chain", "la", "si"], default="la")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--waves", type=int, default=512)
    args = p.parse_args()
    if args.trials < 1 or args.waves < 1:
        p.error("positive trial and wave counts required")
    old = old_package(args.reference)
    info = {
        "reference": old.__version__,
        "candidate": mosaic.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "threads": {
            k: os.getenv(k) for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
        },
        "script": sha(Path(__file__)),
        "trials": args.trials,
    }
    if args.ifc:
        seed = 501
        q = np.random.default_rng(seed).uniform(-0.5, 0.5, (args.waves, 3))
        a, b = old.IFCs.load(args.ifc), mosaic.IFCs.load(args.ifc)
        emit(
            record="workload",
            ifc=args.ifc.name,
            sha256=sha(args.ifc),
            shape=a.B.shape,
            waves=len(q),
            seed=seed,
            **info,
        )
        paired(
            "hessian",
            {"reference": lambda: a.hessian(q), "packed": lambda: b.hessian(q)},
            args.trials,
        )
        paired(
            "frequencies",
            {"reference": lambda: a.frequencies(q), "packed": lambda: b.frequencies(q)},
            args.trials,
        )
    else:
        import torch

        name = args.backend
        atoms = geometry(name, args.case)[0]
        a = old.load_backend(name, tile=64)
        b = mosaic.load_backend(name, tile=64, row_batch=16)
        emit(
            record="workload",
            backend=name,
            case=args.case,
            sha256=a.sha256,
            torch=torch.__version__,
            tile=64,
            row_batch=16,
            **info,
        )
        paired(
            "build",
            {
                "reference": lambda: old.calculate(atoms, a),
                "batch": lambda: mosaic.calculate(atoms, b),
            },
            args.trials,
        )


if __name__ == "__main__":
    main()
