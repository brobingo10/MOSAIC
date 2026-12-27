"""Small opt-in tests of real training, restoration, routing and IFC reuse.

Run once per native environment, e.g. python -m validation.check_generalization mace.
All serialized models are generated locally by this test, outside the trust catalog.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ase import Atoms
from ase.io import write

import mosaic
from mosaic._native import direct as native_derivatives
from mosaic._trained import default_dtype
from mosaic.incremental import IFCCache, Unsupported
from validation import fit_custom
from validation.compare_release import check


def compare(expected, actual, label):
    result = check(expected, actual, extended=True, cross_device=True)
    print(json.dumps(dict(case=label, engine=actual.metadata["engine"], **result)))


def rejected(action, part, error=ValueError):
    try:
        action()
    except error as exc:
        if part.lower() not in str(exc).lower():
            raise
        print("Rejected", str(exc))
        return
    raise AssertionError(f"expected rejection containing {part}")


def train(name, directory, quadratic, probe):
    seed = 20319
    factory, suffix = fit_custom.FACTORIES[name]
    path = directory / ("fit" + suffix)
    training = directory / "training.extxyz"
    write(directory / "heldout.extxyz", fit_custom._cell(2.30, [1.0, 1.05, 1.11]))
    with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
        torch.manual_seed(seed)
        if name == "mace":
            net, energy, export = factory(density=True, correlation=2 if quadratic else 3)
            net.heads = ["local-fit"]
        elif name == "nequip":
            net, energy, export = factory(training, seed=seed)
        else:
            net, energy, export = factory()
        net.double().eval()
        history = fit_custom._fit(net, energy, training)
        net.requires_grad_(False)
        # No intercell bonds on the isolated probe. The full native
        # Hessian is a reference independent of restoration and planning.
        direct = native_derivatives(energy, probe, (1, 1, 1))
        export(path)
    print("Training", name, seed, history[0], history[-1])
    return net, path, direct


def check_probe(direct, result):
    energy, forces, hessian = direct
    assert not np.any(result.R)
    errors = [
        abs(energy - result.metadata["energy_eV"]),
        abs(forces - result.forces).max(),
        abs(hessian.reshape(6, 6) - result.B[0]).max(),
    ]
    print("Native energy/force/IFC errors", *errors)
    assert np.all(np.asarray(errors) < 1e-8)


def run(name, directory, cuda, quadratic=False):
    small = Atoms("SiC", positions=[[0, 0, 0], [1.75, 0.25, 0]], pbc=True, cell=[7, 7, 7])
    native, path, direct = train(name, directory, quadratic, small)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert not mosaic.identify(path)["known_model"]
    kw = {"species_map": fit_custom.SPECIES} if name == "nequip" else {}
    rejected(lambda: mosaic.load_backend(name, path, **kw), "trusted")
    rejected(lambda: mosaic.load_backend(name, path, sha256="0" * 64, **kw), "mismatch")

    def load(**options):
        return mosaic.load_backend(name, path, sha256=digest, **kw, **options)

    net = load()
    print("Checkpoint", digest, net.depth, net.cutoff, getattr(net, "_operator_limit", "ok"))
    atoms = fit_custom._cell(2.30, [1.0, 1.05, 1.11])
    baseline = load(engine="projected")
    ref = mosaic.calculate(atoms, baseline)
    if cuda:
        fast = load(acceleration="cuda", device="cuda:0")
        if name == "sevennet":
            rejected(lambda: mosaic.plan(atoms, fast), "unsupported SevenNet endpoint")
            return
        result = mosaic.calculate(atoms, fast)
        assert result.metadata["engine"] == "gpu-" + name
        compare(ref, result, "CUDA")
        check_probe(direct, mosaic.calculate(small, fast))
        return
    route = {"nequip": "packed", "sevennet": "joint", "mace": "omat"}[name]
    strict = {} if name == "mace" else {"acceleration": route}
    live_ref = mosaic.calculate(
        atoms, mosaic.load_backend(name, model=native, engine="projected", **kw)
    )
    for label, backend in [
        ("checkpoint", load(**strict)),
        ("live", mosaic.load_backend(name, model=native, **kw, **strict)),
        (
            "state",
            mosaic.load_backend(
                name, checkpoint=native.state_dict(), template=native, **kw, **strict
            ),
        ),
    ]:
        result = mosaic.calculate(atoms, backend)
        assert result.metadata["engine"] == route, result.metadata
        compare(ref if label == "checkpoint" else live_ref, result, label)
        if label == "checkpoint":
            check_probe(direct, mosaic.calculate(small, backend))
    if name == "sevennet":
        rejected(lambda: mosaic.plan(atoms, load(acceleration="packed")), "biased")

    # This exactly representable cell has two disconnected identical dimers.
    # Updating one moves only two roots. It also exercises a real cache hit.
    repeat = small.repeat((2, 1, 1))
    full = mosaic.calculate(repeat, baseline)
    covered = mosaic.calculate(repeat, net)
    assert covered.metadata["engine"] == "cover"
    compare(full, covered, "cover")
    cache = IFCCache(net, strict=True)
    compare(full, cache.calculate(repeat), "cache-prime")
    edit = repeat.copy()
    edit.positions[0, 1] += 0.03125
    exact = mosaic.calculate(edit, baseline)
    updated = cache.calculate(edit)
    assert updated.metadata["engine"] == "incremental-" + name
    compare(exact, updated, "cache-update")
    print("Retained", cache.storage())
    attached = IFCCache.from_ifcs(net, covered, strict=True)
    compare(exact, attached.calculate(edit), "cache-attach")
    covered.metadata["sha256"] = "0" * 64
    rejected(lambda: IFCCache.from_ifcs(net, covered, strict=True), "sha256")
    # A raw storage write intentionally bypasses Tensor._version.
    next(parameter for parameter in net.model.parameters() if parameter.numel()).data.add_(0.01)
    rejected(lambda: cache.calculate(edit), "contents changed", Unsupported)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=fit_custom.FACTORIES)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--quadratic", action="store_true", help="test order-two density MACE")
    args = parser.parse_args()
    if args.quadratic and args.name != "mace":
        parser.error("--quadratic requires mace")
    with TemporaryDirectory() as tmp:
        run(args.name, Path(tmp), args.cuda, args.quadratic)
