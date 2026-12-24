"""Build or replay independent reference rows for the additional energy families.

Replay needs only NumPy. For record and check use each model's own environment.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from mosaic import Crystal, IFCs, calculate, load_backend
from mosaic._comparison import TOL, compare, normals
from validation.check_models import geometry, save_rows
from validation.check_projections import check as check_planes

ROOT = Path(__file__).resolve().parent / "results" / "compatibility"
CASES = {
    "allegro": ("sic",),
    "schnet": ("la", "dense"),
    "graph": ("sic",),
    "receiver": ("sic",),
    "chgnet": ("la", "chain", "dense"),
    "chgnet-02": ("la",),
    "chgnet-r2scan": ("la",),
    "mattersim": ("la", "chain", "dense"),
    "tece": ("chain", "la"),
    "prophet": ("chain", "la"),
}
# The largest dense Si controls have thousands of raw plane sums.
# Keep these available separately from the quick default replay.
ALL_CASES = {**CASES, **{m: ("dense",) for m in ("nequip-s", "nequip-m", "nequip-l", "sevennet")}}
CHECKPOINTS = {
    "chgnet": "CHGNet-0.3.0",
    "chgnet-02": "CHGNet-0.2.0",
    "chgnet-r2scan": "CHGNet-r2scan",
    "mattersim": "MatterSim-v1.0.0-5M",
    "tece": "TECE-OAM-RRA-1.0",
    "prophet": "Prophet-OAME-MBD",
    "nequip-s": "NequIP-OAM-S",
    "nequip-m": "NequIP-OAM-M",
    "nequip-l": "NequIP-OAM-L",
    "sevennet": "SevenNet-0 (11Jul2024)",
}


def structure(case):
    if case == "sic":
        return Crystal(
            [[3.75, 0.25, 0.05], [0.12, 8.0, 0.15], [0.1, -0.12, 8.0]],
            [[0.0, 0.0, 0.0], [1.5, 0.12, 0.04], [1.71, 1.81, -0.1]],
            [6, 14, 6],
            [12, 28, 12],
        )
    return Crystal.from_ase(geometry("mace", case)[0])


def demo(name):
    """Deterministic untrained networks for integration, never material predictions."""
    import torch

    if name == "graph":
        from examples.graph_energy import SiteEnergy

        return SiteEnergy()
    if name == "receiver":
        from examples.receiver_energy import example

        return example()
    if name == "allegro":
        from allegro.model import AllegroModel
        from nequip.utils.global_state import global_state_initialized, set_global_state

        if not global_state_initialized():
            set_global_state()
        return AllegroModel(
            seed=42,
            model_dtype="float64",
            r_max=2.65,
            type_names=["C", "Si"],
            avg_num_neighbors=3.0,
            num_layers=2,
            l_max=2,
            num_scalar_features=8,
            num_tensor_features=4,
            do_derivatives=False,
            radial_chemical_embed={
                "_target_": "allegro.nn.TwoBodyBesselScalarEmbed",
                "num_bessels": 4,
            },
        )
    if name == "schnet":
        from torch_geometric.nn.models import SchNet

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(87)
            return SchNet(
                hidden_channels=32,
                num_filters=32,
                num_interactions=3,
                num_gaussians=16,
                cutoff=6.0,
                max_num_neighbors=96,
                atomref=torch.randn(100, 1),
            )
    raise ValueError(f"unknown demonstration network {name}")


def backend(name, device, *, checkpoint=None, engine="auto"):
    if name in CHECKPOINTS:
        source = checkpoint or os.environ.get(name.upper().replace("-", "_") + "_CHECKPOINT")
        if source is None:
            raise ValueError(f"provide the pinned {name} checkpoint")
        net = load_backend(checkpoint=source, device=device, engine=engine)
        if net.describe()["model"] != CHECKPOINTS[name]:
            raise ValueError(f"expected {CHECKPOINTS[name]}")
        return net
    if checkpoint is not None:
        raise ValueError("demo models use deterministic constructors")
    return load_backend(model=demo(name), device=device, engine=engine)


def _paths(directory, key):
    return [directory / (key + suffix) for suffix in (".ifc.npz", ".native.npz")]


def record(directory, key, crystal, model):
    """Measure total-energy derivatives without using the IFC support to size the reference."""
    from mosaic import _native
    from mosaic.validation import _reference, _reference_plan

    table, native = _paths(directory, key)
    if table.exists() or native.exists():
        raise FileExistsError(f"choose an unused output prefix for {key}")
    atoms = crystal.to_ase()
    forward, pairs = _reference(model, atoms)
    method, dims, mapping = _reference_plan(pairs, len(atoms), "auto", None)
    fc = calculate(crystal, model)
    if method == "direct":
        save_rows(native, _native.direct(forward, atoms, dims), mapping, dims, atoms, fc)
    else:
        p = dims[0]
        directions = normals(p)
        data = []
        for i, direction in enumerate(directions, 1):
            data.append(_native.skew_cell(forward, atoms, direction, p))
            if i % 100 == 0 or i == len(directions):
                print(f"{key} measured {i}/{len(directions)} periodic cells", file=sys.stderr)
        energy, forces, rows = map(np.stack, zip(*data, strict=True))
        with native.open("xb") as f:
            np.savez_compressed(
                f,
                sha256=fc.metadata["sha256"],
                positions=atoms.positions,
                numbers=atoms.numbers,
                cell=atoms.cell.array,
                directions=directions,
                energy=energy,
                forces=forces,
                rows=rows,
                labels=np.array(sorted((*k, *v) for k, v in mapping.items()), dtype=np.int64),
            )
    fc.save(table)
    return fc


def replay(directory, key, fc=None):
    table, native = _paths(directory, key)
    if fc is None:
        fc = IFCs.load(table)
    with np.load(native, allow_pickle=False) as data:
        if "directions" in data:
            result = check_planes(fc, native)
        else:
            for attr in ("positions", "numbers", "cell"):
                np.testing.assert_array_equal(getattr(fc.crystal, attr), data[attr])
            if fc.metadata["sha256"] != str(data["sha256"]):
                raise ValueError("different weights")
            mapping = {(i, j, t): (x, y, z) for i, j, t, x, y, z in data["labels"].tolist()}
            ref = float(data["energy"]), data["forces"], data["rows"]
            result = compare(fc, tuple(map(int, data["repeats"])), ref, mapping)
    if not all(np.isfinite(e) and e < TOL for e in result["max_abs"].values()):
        raise ValueError(f"failed reference replay for {key}, {result}")
    return {
        "case": key,
        "engine": fc.metadata["engine"],
        "model": fc.metadata["model"],
        "sha256": fc.metadata["sha256"],
        "device": fc.metadata["device"],
        "native_cells": result.get("native_supercells", 1),
        "reference_atoms": result["reference_atoms"],
        "blocks": result["blocks"],
        "translations": len(fc.R),
        "max_abs": result["max_abs"],
        "reversed_phase_error_eV_A2": result["reversed_phase_error_eV_A2"],
        "gamma_only_error_eV_A2": result["gamma_only_error_eV_A2"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "check", "replay"))
    parser.add_argument("model", choices=ALL_CASES, nargs="?")
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cases", nargs="+", choices=("la", "dense", "sic", "chain"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument(
        "--include-dense", action="store_true", help="also replay the four large Si controls"
    )
    args = parser.parse_args()
    if args.include_dense and (args.mode != "replay" or args.model):
        parser.error("--include-dense is for replay with no model specified")
    if args.cases and (not args.model or set(args.cases) - set(ALL_CASES[args.model])):
        parser.error("choose valid cases for a single model")
    if args.mode != "replay" and not args.model:
        parser.error("choose one model in its own native environment")
    if args.mode == "record":
        args.directory.mkdir(exist_ok=True, parents=True)
    if args.mode != "replay":
        import torch

        torch.set_num_threads(1)
        model = backend(args.model, args.device, checkpoint=args.checkpoint)
    records = []
    models = ALL_CASES if args.include_dense else CASES
    for name in [args.model] if args.model else models:
        for case in args.cases or ALL_CASES[name]:
            key = name + "-" + case
            fc = None
            if args.mode == "record":
                fc = record(args.directory, key, structure(case), model)
            elif args.mode == "check":
                fc = calculate(structure(case), model)
            result = replay(args.directory, key, fc)
            records.append(result)
            if not args.summary:
                print(json.dumps(result, allow_nan=False), flush=True)
    if args.summary:
        print(
            json.dumps(
                {
                    "cases": len(records),
                    "ordered_blocks": sum(r["blocks"] for r in records),
                    "max_image_error_eV_A2": max(
                        r["max_abs"]["image_blocks_eV_A2"] for r in records
                    ),
                },
                indent=2,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
