"""One readout gradient step on a synthetic target, then a blind IFC comparison.

Use the trusted reference files from the recorded validation set, one native
environment per invocation. This is a regression fixture, not a potential.
"""

import argparse
import gc
import hashlib
import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ase import Atoms

import mosaic
from mosaic import _native
from mosaic._trained import default_dtype
from mosaic.checkpoints import _snapshot
from validation.check_generalization import compare, rejected

WEIGHTS = {
    "mace": "readouts.1.linear_2.weight",
    "sevennet": "reduce_hidden_to_energy.linear.weight",
    "nequip": "model.func.per_atom_energy_readout.mlp_module.mlp.0.weight",
    "tace": "readout_fn.energy_readouts.0.linear2.1.weight",
    "chgnet": "mlp.layers.7.weight",
    "mattersim": "final.g.2.linear.weight",
}


def native_energy(net):
    if net.name in ("chgnet", "mattersim"):
        return net.reference
    return partial(getattr(_native, net.name + "_energy"), net.model)


def step(net, atoms, key):
    # A single normalized step towards E + 0.01 eV, fitting only a linear readout.
    with default_dtype(torch.float64):
        weight = net.model.get_parameter(key)
        weight.requires_grad_(True)
        energy = native_energy(net)(atoms)[0]
        (derivative,) = torch.autograd.grad(energy, weight)
        weight.requires_grad_(False)
        change = 0.005 * derivative / derivative.square().sum()
        print("Gradient step", key, float(change.norm()), energy.item())
        assert 0 < change.norm() < 1.0
        return weight + change, energy.item()


def run(name, path, cuda):
    fields = name in ("chgnet", "mattersim")
    training = Atoms(
        "Cu3", positions=[[0, 0, 0], [2.5, 0, 0], [1.25, 2.25, 0]], cell=[14] * 3, pbc=True
    )
    atoms = training.copy()
    atoms.positions[2, 1] = 2.125
    source = Path(os.environ[name.upper() + "_CHECKPOINT"])
    net = mosaic.load_backend(name, source)
    original = net.sha256
    key = WEIGHTS[name]
    value, initial = step(net, training, key)
    if name == "tace":
        # Test both weights-only restoration and native constructor validation.
        del net
        gc.collect()
        with _snapshot(source, name, sha256=original) as verified:
            obj = torch.load(verified.path, map_location="cpu", weights_only=True)
        obj["state_dict"][key] = value
        torch.save(obj, path)
        del obj
        options = {}
    else:
        torch.save(dict(net.model.state_dict(), **{key: value}), path)
        options = {"template": net.model}
    gc.collect()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest != original and not mosaic.identify(path)["known_model"]
    print("Fine-tuned", name, digest)
    rejected(lambda: mosaic.load_backend(name, path, **options), "trusted")
    rejected(lambda: mosaic.load_backend(name, path, sha256=original, **options), "mismatch")
    if name == "tace":
        rejected(lambda: mosaic.load_backend(name, path, trust_checkpoint=True), "trusted")

    def load(**settings):
        return mosaic.load_backend(name, path, sha256=digest, **options, **settings)

    route = {"nequip": "packed", "sevennet": "packed", "tace": "joint"}.get(
        name, "invariant" if fields else "auto"
    )
    restored = load(acceleration=route)
    assert torch.equal(restored.model.get_parameter(key), value)
    print("Restoration", restored.describe()["model"], getattr(restored, "_operator_limit", "ok"))
    with default_dtype(torch.float64):
        after = native_energy(restored)(training)[0].item()
        assert abs(after - initial - 0.005) < 1e-9, (after, initial)
        energy, forces, hessian = _native.direct(native_energy(restored), atoms, (1, 1, 1))
    if name == "tace":
        ref = restored._baseline_build(mosaic.Crystal.from_ase(atoms))
    else:
        ref = mosaic.calculate(atoms, load(engine="graph" if fields else "projected"))
    if cuda:
        del restored
        gc.collect()
        restored = load(device="cuda:0", acceleration="cuda")
    forecast = mosaic.plan(atoms, restored)
    print("Forecast", forecast["engine"], forecast.get("acceleration_fallback"))
    result = mosaic.calculate(atoms, restored)
    expected = "gpu-" + name if cuda else "omat" if name == "mace" else route
    assert forecast["engine"] == result.metadata["engine"] == expected
    compare(ref, result, "readout-fit")
    # A separated triangle has no intercell bonds, so native total-energy
    # differentiation gives every nonzero block independently.
    assert not np.any(result.R)
    errors = [
        abs(energy - result.metadata["energy_eV"]),
        abs(forces - result.forces).max(),
        abs(hessian.reshape(9, 9) - result.B[0]).max(),
    ]
    print("Native energy/force/IFC errors", *errors)
    assert np.all(np.asarray(errors) < 1e-8)
    if name in ("nequip", "sevennet", "tace") and not cuda:
        # Nontrivial proper axial action on an isosceles triangle.
        del restored
        gc.collect()
        point = load(acceleration="point") if name != "tace" else load(acceleration="auto")
        compare(ref, mosaic.calculate(atoms, point), "automatic" if name == "tace" else "point")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=WEIGHTS)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.cuda and args.name in ("chgnet", "mattersim"):
        parser.error("the CUDA checks cover MACE, NequIP, SevenNet and TACE")
    with TemporaryDirectory() as tmp:
        run(args.name, Path(tmp) / "fitted.pt", args.cuda)
