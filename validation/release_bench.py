"""One loaded-model arm. Run the same script with v0.6.1 and the candidate.

Use a fresh output directory per arm. Pass --reference with the first
arm's directory in subsequent interpreters. Keep native environments separate.
"""

import argparse
import gc
import hashlib
import json
import resource
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from ase import Atoms

import mosaic
from validation.extended_models import demo, structure

if __package__:
    from .compare_release import check
else:
    # With python -P, the script directory is absent. Only add this
    # candidate validation directory after importing the selected tree.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from compare_release import check


def fixture(case):
    if case in ("diamond", "skew", "near", "medium"):
        a = 3.5 if case == "medium" else 4.375
        cell = a * (1 - np.eye(3))
        x = np.array([[0.0, 0.0, 0.0], [a / 2] * 3])
        if case in ("skew", "near"):
            w = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
            offsets = np.array([[-1, 0, 0], [0, 1, -1], [1, 0, 1], [0, 0, 0]]) @ w
            offsets[[0, 2], 0] += 1
            x = x[[1, 0, 0, 1]] + offsets @ cell
            cell = w @ cell
            if case == "near":
                x[-1, 0] = np.nextafter(x[-1, 0], np.inf)
        atoms = Atoms("Si" + str(len(x)), positions=x, cell=cell, pbc=True)
        if len(x) == 4:
            mass = atoms.get_masses()
            mass[0] += 0.25
            atoms.set_masses(mass)
    elif case == "si8":
        from ase.build import bulk

        atoms = bulk("Si", "diamond", a=5.54, cubic=True)
        atoms.positions += np.random.default_rng(404801).normal(0, 0.006, (8, 3))
    elif case == "dimer":
        atoms = Atoms(
            "SiCu",
            positions=[[0.5, 0.25, 0.125], [2.875, 1.0, 0.625]],
            cell=[16.0, 15.5, 15.0],
            pbc=True,
        )
    elif case == "wire":
        atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[2.4375, 13, 13], pbc=True)
    elif case.startswith("edit"):
        n = int(case[4:])
        pos = np.random.default_rng(14127 + n).uniform(-0.077, 0.077, (n, 3)) + [0.2, 6.5, 6.5]
        pos[:, 0] += 3.24 * np.arange(n)
        atoms = Atoms(
            numbers=np.where(np.arange(n) % 5 == 1, 28, 29),
            positions=pos,
            cell=[n * 3.24, 13, 13],
            pbc=True,
        )
    else:
        return structure(case)
    return mosaic.Crystal.from_ase(atoms)


def edits(base):
    for scale in (1.0, 1.25, 1.5):
        a = base.to_ase()
        a.positions[0] += scale * np.array([0.07, -0.02, 0.017])
        yield mosaic.Crystal.from_ase(a)


def timed(fn, cuda):
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        entry = torch.cuda.memory_allocated()
    start = perf_counter_ns()
    result = fn()
    if cuda:
        torch.cuda.synchronize()
    record = {
        "ms": (perf_counter_ns() - start) * 1e-6,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if cuda:
        record.update(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            temporary=torch.cuda.max_memory_allocated() - entry,
        )
    return result, record


def write_json(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)


def verify(a, key, t, fc):
    name = f"{key}-{t}.npz"
    dest = a.output / name
    fc.save(dest)
    reopened = mosaic.IFCs.load(dest)
    if not np.array_equal(fc.R, reopened.R) or not np.array_equal(fc.B, reopened.B):
        raise ValueError("archive roundtrip")
    reference = mosaic.IFCs.load((a.reference or a.output) / f"{key}-0.npz")
    result = check(reference, reopened, extended=True)
    if a.task == "cache" and result["nu_THz"] >= 2e-6:
        raise ValueError("signed cache frequencies")
    if not np.array_equal(reference.R, fc.R):
        raise ValueError("ordered shifts")
    return dict(result, archive=name, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def spectral(a, fc, solver, case, t):
    q = np.random.default_rng(1807).random((512, 3))
    q[:2] = [[0, 0, 0], [1e-11, 0, 0]]
    values, record = timed(
        lambda: solver.frequencies(fc, q) if solver else fc.frequencies(q), a.cuda
    )
    name = f"{case}-spectrum-{t}.npy"
    np.save(a.output / name, values, allow_pickle=False)
    ref = np.load((a.reference or a.output) / f"{case}-spectrum-0.npy", allow_pickle=False)

    def square(x):
        return x * abs(x)

    delta = float(abs(square(ref) - square(values)).max())
    signed = float(abs(ref - values).max())
    strong = abs(square(ref)) > 1e-8
    if not (
        delta < 1e-8
        and signed < 2e-6
        and np.array_equal(np.signbit(values[strong]), np.signbit(ref[strong]))
    ):
        raise ArithmeticError((delta, signed))
    return dict(
        record,
        engine=solver.last["engine"] if solver else "numpy",
        nu2=delta,
        nu_THz=signed,
        negative=int((square(ref) < -1e-8).sum()),
    )


def run(a, net, case):
    base = fixture(case)
    cache = a.task == "cache"
    cases = list(edits(base)) if cache else [base]
    head = mosaic.plan(base, net)
    write_json(a.output / (case + "-plan.json"), head)
    anchor = None
    if cache or a.task == "spectra":
        anchor = mosaic.calculate(base, net)
        verify(a, case + "-anchor", 0, anchor)
    context = nullcontext()
    if a.task == "spectra" and not a.stock:
        from mosaic.gpu import Spectrum

        context = Spectrum(device=a.device)
    samples = []
    with context as solver:
        for t in range(a.warmups + a.repeats):
            gc.collect()
            record = {"warmup": t < a.warmups, "trial": t, "case": case, "builds": []}
            target = net
            if cache and not a.stock:
                from mosaic.incremental import IFCCache

                target, setup = timed(
                    lambda: IFCCache.from_ifcs(
                        net, anchor, aggregate=a.aggregate, trusted=a.trusted, strict=True
                    ),
                    a.cuda,
                )
                record["attachment"] = setup
            if a.task == "spectra":
                record["spectrum"] = spectral(a, anchor, solver, case, t)
            else:
                for j, c in enumerate(cases):
                    plan = mosaic.plan(c, target) if cache else head
                    fc, r = timed(lambda c=c, target=target: mosaic.calculate(c, target), a.cuda)
                    if fc.metadata["engine"] != plan["engine"]:
                        raise ValueError((plan["engine"], fc.metadata["engine"]))
                    if cache and not a.stock:
                        r["cache"] = target.last
                        if target.last["mode"] != plan["reuse"]["mode"]:
                            raise AssertionError("changed cache route")
                    r.update(engine=fc.metadata["engine"], **verify(a, case + str(j), t, fc))
                    record["builds"].append(r)
                    del fc
            samples.append(record)
            with (a.output / "samples.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
    print(
        case,
        head["engine"],
        head.get("acceleration_fallback", ""),
        "OK",
        len(samples),
        "rss_KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["compare", "check", "cache", "spectra"])
    p.add_argument("case", nargs="+")
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--acceleration", default="auto")
    p.add_argument("--workspace-mib", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--candidate", type=Path, help="also check candidate output with v0.6.1")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--trusted", action="store_true")
    a = p.parse_args()
    if a.warmups < 0 or a.repeats < 1 or len(set(a.case)) != len(a.case):
        p.error("need unique cases and at least one measured trial")
    a.output.mkdir(exist_ok=True)
    if (a.output / "samples.jsonl").exists():
        raise ValueError("use a fresh output")
    a.stock = mosaic.__version__ == "0.6.1"
    a.cuda = a.device.startswith("cuda")
    options = {} if a.stock else {"acceleration": a.acceleration}
    if a.workspace_mib and not a.stock:
        options["workspace_bytes"] = a.workspace_mib << 20
    if a.model in ("schnet", "graph", "receiver", "allegro"):
        net = mosaic.load_backend(model=demo(a.model), engine="auto", device=a.device, **options)
    else:
        net = mosaic.load_backend(a.model, device=a.device, engine="auto", **options)
    write_json(
        a.output / "model.json",
        {
            "version": mosaic.__version__,
            "model": net.describe(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "threads": torch.get_num_threads(),
            "device": a.device,
            "options": options,
            "task": a.task,
            "aggregate": a.aggregate,
            "trusted": a.trusted,
            "warmups": a.warmups,
            "repeats": a.repeats,
        },
    )
    for case in a.case:
        run(a, net, case)
    if a.candidate:
        if not a.stock or not a.reference:
            p.error("--candidate requires the final v0.6.1 arm and --reference")
        paths = sorted(a.candidate.glob("*-0.npz"))
        if not paths:
            raise ValueError("missing candidate archives")
        results = {}
        for path in paths:
            old = mosaic.IFCs.load(a.reference / path.name)
            new = mosaic.IFCs.load(path)
            if not np.array_equal(old.R, new.R):
                raise ValueError("labels with the old reader")
            results[path.name] = check(old, new, extended=True)
        write_json(a.output / "compatibility.json", results)


if __name__ == "__main__":
    main()
