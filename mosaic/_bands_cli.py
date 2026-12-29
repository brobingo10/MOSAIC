"""CLI bindings for saved-IFC dispersions."""

import argparse
import sys
from pathlib import Path
from zipfile import BadZipFile

from ._cli_json import json_option
from .bands import SymmetryError, band_structure
from .ifc import IFCs
from .phonons import DeviceUnavailable


def add_parser(cmds):
    sub = cmds.add_parser(
        "bands",
        help="calculate a labeled phonon dispersion from saved IFCs",
        description="All signed modes in THz, sorted at each q. With no files, print CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog="""Examples
  mosaic bands demo.npz --path auto -o bands.csv --plot bands.pdf
  mosaic bands demo.npz --path 'GAMMA:0,0,0 X:.5,0,0 | L:.5,.5,.5 GAMMA:0,0,0'

Automatic labels refer to the associated primitive cell. Larger input
cells retain folded branches. Negative frequencies denote imaginary modes.""",
    )
    sub.add_argument("ifc", help="saved IFC .npz")
    sub.add_argument(
        "--path",
        default="auto",
        help="auto (default, bands extra) or quoted LABEL:qx,qy,qz vertices in the "
        "IFC reciprocal basis, with | between disconnected groups",
    )
    sub.add_argument(
        "--symprec",
        type=float,
        default=1e-5,
        help="automatic symmetry tolerance in Å (default 1e-5)",
    )
    sub.add_argument("--intervals", type=int, default=40, help="steps per segment (default 40)")
    add_execution_options(sub)
    sub.add_argument("-o", "--output", type=Path, help="new CSV file")
    sub.add_argument("--plot", type=Path, help="new PDF or SVG file (plots extra)")


def add_execution_options(sub):
    sub.add_argument("--device", default="cpu", help="cpu (default), auto, cuda or cuda:INDEX")
    sub.add_argument("--batch", type=int, help="maximum waves per batch (CPU 64, CUDA 8192)")
    sub.add_argument("--workspace-bytes", type=int, help="CUDA buffer budget (default 256 MiB)")
    sub.add_argument(
        "--fourier",
        choices=("auto", "cpu"),
        default="auto",
        help="use cpu for host Fourier assembly even with a CUDA solve",
    )
    json_option(sub)


def execution_options(a):
    return {
        "device": a.device,
        "batch": a.batch,
        "workspace_bytes": a.workspace_bytes,
        "fourier": a.fourier,
    }


class _InvalidArchive(ValueError):
    pass


def load_archive(filename):
    try:
        return IFCs.load(filename)
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
        raise _InvalidArchive(f"Invalid IFC archive {filename} ({exc}). Check the file.") from exc


def run(a):
    for file in (a.output, a.plot):
        if file is not None and file.exists():
            raise FileExistsError(f"refusing to overwrite {file}")
    fc = load_archive(a.ifc)
    bands = band_structure(
        fc, a.path, symprec=a.symprec, intervals=a.intervals, **execution_options(a)
    )
    if a.output or a.plot:
        bands.save(csv=a.output, plot=a.plot)
    points, modes = bands.frequencies.shape
    if a.json:
        return {
            "ifc": a.ifc,
            "csv": str(a.output) if a.output else None,
            "plot": str(a.plot) if a.plot else None,
            "points": points,
            "modes": modes,
            "segments": len(bands.segments),
            "breaks": sum(s.break_before for s in bands.segments),
            "ticks": bands.ticks,
            "frequency_min": float(bands.frequencies.min()),
            "frequency_max": float(bands.frequencies.max()),
            "units": bands.units,
            "path": bands.metadata,
            "execution": bands.execution,
        }
    if not (a.output or a.plot):
        return bands.write_csv(sys.stdout)
    outputs = ", ".join(str(file) for file in (a.output, a.plot) if file)
    if a.path == "auto":
        info = bands.metadata
        print(
            f"{info['convention']} | {info['spacegroup_international']} "
            f"(No. {info['spacegroup_number']}) | symprec {a.symprec:g} Å"
        )
    print(f"{points} q points | {modes} modes (THz) | {len(bands.segments)} segments")
    print("  ".join(label for _, label in bands.ticks))
    print(f"Wrote {outputs}")


def _error(exc, command):
    if isinstance(exc, ImportError):
        code, hint = (
            "missing_dependency",
            "Install the indicated dependency or choose CPU and a manual path.",
        )
    elif isinstance(exc, DeviceUnavailable):
        code, hint = (
            "device_unavailable",
            "Check CUDA visibility and solver limits or use --device cpu.",
        )
    elif isinstance(exc, SymmetryError):
        code, hint = "symmetry_failed", "Check --symprec or supply explicit labeled vertices."
    elif isinstance(exc, _InvalidArchive):
        code, hint = "invalid_archive", "Use an archive from 'mosaic example' or 'mosaic build'."
    elif isinstance(exc, FileExistsError):
        code, hint = "output_exists", "Choose new and distinct CSV and plot paths."
    elif isinstance(exc, OSError):
        code, hint = "io_error", "Check the input path, output directories and permissions."
    elif isinstance(exc, (argparse.ArgumentError, ValueError, TypeError, OverflowError)):
        code, hint = "invalid_arguments", f"See 'mosaic {command} --help' for options and examples."
    elif isinstance(exc, (MemoryError, getattr(sys.modules.get("torch"), "OutOfMemoryError", ()))):
        code, hint = "memory_error", "Check --workspace-bytes and --batch or use --device cpu."
    else:
        code, hint = "calculation_failed", "Check the IFC table and the requested path."
    return {"code": code, "message": str(exc) or type(exc).__name__, "hint": hint}
