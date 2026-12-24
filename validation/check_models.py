"""Rebuild IFCs and test them against independent native total-energy derivatives."""

import argparse
import gc
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

from mosaic import calculate, load_backend
from mosaic._comparison import TOL, WAVES, block_error, blocks, compare, maximum

ROOT = Path(__file__).resolve().parents[1]


def geometry(backend, case, *, depth=6):
    """Return structure, native control repeat, and whether it resolves every image."""
    from ase import Atoms
    from ase.io import read

    if case == "la":
        nz = 2 * depth + 1 if backend in ("nequip", "sevennet") else 11
        return read(ROOT / "examples/la.extxyz"), (1, 1, nz), True
    if case == "chain":
        # First and second self-images enter at 6 Å, only first images at 4.5 Å.
        atoms = Atoms(
            "Cu",
            positions=[[0.12, 0.2, -0.3]],
            cell=[[2.47, 0.22, -0.13], [0.0, 12.0, 0.0], [0.0, 0.0, 13.0]],
            pbc=True,
        )
        nx = {"mace": 17, "tace": 41, "sevennet": 8 * depth + 1, "nequip": 8 * depth + 1}[backend]
        return atoms, (nx, 1, 1), True
    if case == "si" or (case == "dense" and backend == "mace"):
        a = 4.4 if case == "si" else 2.715
        atoms = Atoms(
            "Si2",
            positions=[[0.0, 0.0, 0.0], [a / 2 + 0.03, a / 2 - 0.02, a / 2 + 0.01]],
            cell=[[0, a, a], [a, 0, a], [a, a, 0]],
            pbc=True,
        )
        resolved = case == "si" and (backend == "mace" or (backend == "nequip" and depth == 2))
        return atoms, (5, 5, 5) if resolved else (3, 2, 1), resolved
    raise ValueError("unknown case or unsupported backend for this control")


def wrap_test(atoms, fc, backend):
    new = atoms.copy()
    shift = np.zeros((len(atoms), 3), dtype=int)
    shift[1] = [1, -1, 1]
    new.positions += shift @ atoms.cell.array
    moved = calculate(new, backend)
    expected = {(i, j, tuple(r + shift[i] - shift[j])): b for (i, j, r), b in blocks(fc).items()}
    pos = fc.hessian(WAVES, gauge="position") - moved.hessian(WAVES, gauge="position")
    return {
        "relabelled_blocks_eV_A2": block_error(expected, blocks(moved)),
        "position_gauge_eV_A2": maximum(pos),
    }


def save_rows(destination, reference, table, repeats, atoms, fc):
    """Store the native rows and independent integer labels for NumPy replay."""
    images = sorted((*key, *r) for key, r in (table or {}).items())
    with Path(destination).open("xb") as stream:
        np.savez_compressed(
            stream,
            energy=reference[0],
            forces=reference[1],
            rows=reference[2],
            repeats=repeats,
            labels=np.asarray(images, dtype=np.int64).reshape(-1, 6),
            positions=atoms.positions,
            cell=atoms.cell.array,
            numbers=atoms.numbers,
            sha256=fc.metadata["sha256"],
            modal=fc.metadata.get("modal") or "",
            head=fc.metadata.get("head") or "",
        )


def check(backend, checkpoint, case, *, save=None, save_reference=None, modal=None, head=None):
    from mosaic._native import labels
    from validation.reference import MACE, NEQUIP, SEVENNET, direct, load_native

    for output in (save, save_reference):
        if output is not None and Path(output).exists():
            raise FileExistsError(output)
    options = {} if modal is None else {"modal": modal}
    if head is not None:
        options["head"] = head
    if backend in ("mace", "nequip", "sevennet"):
        with Path(checkpoint).expanduser().open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        published = {"nequip": NEQUIP, "mace": MACE, "sevennet": SEVENNET}[backend]
        if digest not in published:
            raise ValueError("unknown published checkpoint, use mosaic validate for custom weights")
        cutoff, depth = published[digest]
        options["sha256"] = digest
    else:
        cutoff, depth = 6.0, 5
    model = load_backend(backend, checkpoint, tile=8, **options)
    atoms, repeats, resolved = geometry(backend, case, depth=depth)
    table = labels(atoms, cutoff, depth, repeats) if resolved else None
    fc = calculate(atoms, model)
    extra = wrap_test(atoms, fc, model) if len(atoms) > 1 and case != "dense" else {}
    del model
    gc.collect()
    native = load_native(backend, checkpoint)
    reference = direct(backend, native, atoms, repeats, modal=modal, head=head)
    result = compare(fc, repeats, reference, table)
    result["max_abs"].update(extra)
    if any(not np.isfinite(e) or e >= TOL for e in result["max_abs"].values()):
        raise ValueError(f"reference disagreement {result}")
    result.update(
        case=case,
        metadata=fc.metadata,
        diagnostics=fc.diagnostics(),
        python=platform.python_version(),
        numpy=np.__version__,
        tolerance=TOL,
    )
    if save_reference is not None:
        save_rows(save_reference, reference, table, repeats, atoms, fc)
    if save is not None:
        fc.save(save)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("tace", "mace", "nequip", "sevennet"))
    parser.add_argument("case", choices=("la", "si", "chain", "dense"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--modal", help="SevenNet modality")
    parser.add_argument("--head", help="MACE energy head")
    parser.add_argument("--save", type=Path, help="new archive, written only after validation")
    parser.add_argument(
        "--save-reference", type=Path, help="write the native central rows and image map"
    )
    args = parser.parse_args()
    path = args.checkpoint or os.environ.get(args.backend.upper() + "_CHECKPOINT")
    if not path:
        parser.error("supply a checkpoint or set the appropriate environment variable")
    result = check(
        args.backend,
        path,
        args.case,
        save=args.save,
        save_reference=args.save_reference,
        modal=args.modal,
        head=args.head,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
