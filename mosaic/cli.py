"""Command line for building one reusable IFC table and querying it many times."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from . import Crystal, IFCs, __version__, calculate, mesh, path


def _parser():
    parser = argparse.ArgumentParser(prog="mosaic", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    for name, msg in (
        ("plan", "estimate TACE graph work without loading weights"),
        ("build", "compute FP64 TACE-OAM-L IFCs from a periodic structure"),
    ):
        sub = cmds.add_parser(name, help=msg)
        sub.add_argument("structure", type=Path, help="one ASE-readable periodic frame")
        if name == "build":
            sub.add_argument("output", type=Path, help="new IFC .npz")
            sub.add_argument(
                "--checkpoint",
                default=os.environ.get("TACE_CHECKPOINT"),
                help="local TACE-OAM-L.pt, defaults to TACE_CHECKPOINT",
            )
            sub.add_argument("--device", default="cpu")
            sub.add_argument("--tile", type=int, default=256)
    sub = cmds.add_parser("convert", help="import archived Worker 20 runs or Worker 19 stencils")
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


def _run(a):
    if a.cmd == "phonons":
        return _phonons(a)
    if a.cmd == "inspect":
        fc = IFCs.load(a.ifc)
    else:
        if a.cmd != "plan" and a.output.exists():
            raise FileExistsError(f"refusing to overwrite {a.output}")
        if a.cmd == "convert":
            from .archive import from_stencil, from_worker20

            fc = from_worker20(a.source) if a.source.is_dir() else from_stencil(a.source)
        else:
            from ase.io import read

            from .tace import TACE, plan

            frames = read(a.structure, index=":")
            if len(frames) != 1:
                raise ValueError("expected one structure")
            c = Crystal.from_ase(frames[0])
            if a.cmd == "plan":
                print(json.dumps(plan(c), indent=2))
                return
            if not a.checkpoint:
                raise ValueError("provide --checkpoint or set TACE_CHECKPOINT")
            start = perf_counter()
            model = TACE(a.checkpoint, device=a.device, tile=a.tile)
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
