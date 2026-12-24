"""Command line for building one reusable IFC table and querying it many times."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from . import (
    BACKENDS,
    Crystal,
    IFCs,
    __version__,
    calculate,
    load_backend,
    mesh,
    path,
    plan,
    validate,
)


def _species_map(text):
    data = json.loads(text)
    if not isinstance(data, dict) or not data or not all(isinstance(t, str) for t in data.values()):
        raise argparse.ArgumentTypeError("expected a JSON map from chemical symbols to model types")
    return data


def _parser():
    parser = argparse.ArgumentParser(prog="mosaic", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    for name, msg in (
        ("plan", "estimate image support for a trained model"),
        ("build", "compute FP64 image-resolved IFCs from a periodic structure"),
        ("describe", "inspect a trusted trained model without a structure"),
        ("validate", "check each image against derivatives of the original total energy"),
    ):
        sub = cmds.add_parser(name, help=msg)
        if name in ("describe", "validate"):
            sub.add_argument(
                "--backend", choices=[b for b in BACKENDS if b != "tace"], required=True
            )
        if name == "validate":
            sub.add_argument("structure", type=Path, help="one ASE frame or a MOSAIC IFC .npz")
            sub.add_argument("--method", choices=("auto", "direct", "skew"), default="auto")
            sub.add_argument(
                "--repeats",
                type=int,
                nargs=3,
                metavar=("NX", "NY", "NZ"),
                help="direct supercell, must resolve every image",
            )
            sub.add_argument("--plan-only", action="store_true", help="estimate the reference size")
            sub.add_argument(
                "--save", type=Path, help="save IFCs only after a successful comparison"
            )
        elif name != "describe":
            sub.add_argument("structure", type=Path, help="one ASE-readable periodic frame")
            sub.add_argument("--backend", choices=BACKENDS, default="tace", help="default: tace")
        sub.add_argument(
            "--checkpoint",
            type=Path,
            help="model file (default MACE_CHECKPOINT, NEQUIP_CHECKPOINT, SEVENNET_CHECKPOINT or TACE_CHECKPOINT)",
        )
        sub.add_argument("--head", help="MACE energy head for multi-head models")
        sub.add_argument("--modal", help="SevenNet modality for multi-fidelity models")
        sub.add_argument("--model-key", help="NequIP model key in a multi-model file")
        sub.add_argument(
            "--species-map",
            type=_species_map,
            help='NequIP JSON map, e.g. {"Si":"type0","C":"type1"}',
        )
        sub.add_argument("--sha256", help="authorize loading this exact trusted model file")
        sub.add_argument(
            "--trust-checkpoint",
            action="store_true",
            default=None,
            help="allow loading a private checkpoint without a pin (can execute code)",
        )
        if name == "build":
            sub.add_argument("output", type=Path, help="new IFC .npz")
            sub.add_argument(
                "--convention",
                choices=("native", "legacy"),
                help="TACE precision, native (default) or legacy (MOSAIC 0.1)",
            )
        if name in ("build", "validate"):
            sub.add_argument("--device", default="cpu")
            sub.add_argument("--tile", type=int, default=256)
            sub.add_argument(
                "--mace-fast",
                action="store_true",
                default=None,
                help="use the OMAT-0-medium bond response when eligible, otherwise generic MACE",
            )
            sub.add_argument(
                "--row-batch",
                type=int,
                help="CPU images per derivative batch for MACE, NequIP or SevenNet (default scalar)",
            )
    sub = cmds.add_parser("convert", help="import a legacy run directory or a compact IFC stencil")
    sub.add_argument("source", type=Path, help="full run directory or stencil.npz")
    sub.add_argument("output", type=Path)
    sub = cmds.add_parser("inspect", help="show IFC diagnostics and provenance as JSON")
    sub.add_argument("ifc")
    sub = cmds.add_parser("phonons", help="write q and sorted signed frequencies in THz as CSV")
    sub.add_argument("ifc")
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--q", type=float, nargs=3, action="append", help="fractional q, repeatable")
    which.add_argument("--file", type=Path, help="whitespace-separated fractional q triples")
    which.add_argument("--mesh", type=int, nargs=3, help="Gamma-centered grid dimensions")
    sub.add_argument("--intervals", type=int, help="interpolate each segment with this many steps")
    sub.add_argument(
        "--batch", type=int, default=64, help="waves per Fourier and eigensolver batch"
    )
    sub.add_argument("-o", "--output", type=Path, help="new CSV file, otherwise stdout")
    return parser


def _phonons(a):
    if a.mesh and a.intervals is not None:
        raise ValueError("--intervals requires --q or --file")
    q = mesh(a.mesh) if a.mesh else np.loadtxt(a.file, ndmin=2) if a.file else np.asarray(a.q)
    if a.intervals is not None:
        q = path(q, a.intervals)
    fc = IFCs.load(a.ifc)
    freq = (
        fc.mesh_frequencies(a.mesh, batch=a.batch) if a.mesh else fc.frequencies(q, batch=a.batch)
    )
    header = "qx,qy,qz," + ",".join(f"nu_{i + 1}_THz" for i in range(freq.shape[1]))
    stream = a.output.open("x") if a.output else sys.stdout
    try:
        np.savetxt(
            stream,
            np.column_stack((q, freq)),
            delimiter=",",
            header=header,
            comments="",
            fmt="%.17g",
        )
    finally:
        if a.output:
            stream.close()


def _model_options(a):
    options = {}
    for key, name in (
        ("head", "mace"),
        ("mace_fast", "mace"),
        ("modal", "sevennet"),
        ("convention", "tace"),
        ("model_key", "nequip"),
        ("species_map", "nequip"),
    ):
        if getattr(a, key, None) is not None:
            if name != a.backend:
                raise ValueError(f"--{key.replace('_', '-')} requires --backend {name}")
            options[key] = getattr(a, key)
    for key in ("sha256", "trust_checkpoint"):
        if getattr(a, key) is not None:
            if a.backend == "tace":
                raise ValueError("TACE requires the pinned checkpoint")
            options[key] = getattr(a, key)
    for key in ("checkpoint", "device", "tile", "row_batch"):
        if getattr(a, key, None) is not None:
            options[key] = getattr(a, key)
    return options


def _run(a):
    if a.cmd == "phonons":
        return _phonons(a)
    if a.cmd == "inspect":
        fc = IFCs.load(a.ifc)
    else:
        if a.cmd in ("build", "convert") and a.output.exists():
            raise FileExistsError(f"refusing to overwrite {a.output}")
        if a.cmd == "convert":
            from .archive import from_stencil, from_worker20

            fc = from_worker20(a.source) if a.source.is_dir() else from_stencil(a.source)
        else:
            options = _model_options(a)
            if a.cmd == "describe":
                model = load_backend(a.backend, **options)
                print(json.dumps(model.describe(), indent=2, allow_nan=False))
                return
            if a.cmd == "validate" and a.structure.suffix == ".npz":
                c = IFCs.load(a.structure)
            else:
                from ase.io import read

                frames = read(a.structure, index=":")
                if len(frames) != 1:
                    raise ValueError("expected one structure")
                c = Crystal.from_ase(frames[0])
            if a.cmd == "plan":
                print(json.dumps(plan(c, a.backend, **options), indent=2, allow_nan=False))
                return
            if a.cmd == "validate":
                report = validate(
                    c,
                    a.backend,
                    method=a.method,
                    repeats=a.repeats,
                    plan_only=a.plan_only,
                    save=a.save,
                    **options,
                )
                print(json.dumps(report, indent=2, allow_nan=False))
                return
            start = perf_counter()
            model = load_backend(a.backend, **options)
            model_ready = perf_counter()
            fc = calculate(c, model)
            print(
                f"Model load {model_ready - start:.3f} s, IFC construction "
                f"{perf_counter() - model_ready:.3f} s",
                file=sys.stderr,
            )
        fc.save(a.output)
    print(json.dumps(dict(**fc.diagnostics(), metadata=fc.metadata), indent=2, allow_nan=False))


def main(argv=None):
    parser = _parser()
    try:
        _run(parser.parse_args(argv))
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
