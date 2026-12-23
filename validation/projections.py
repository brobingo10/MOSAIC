"""Independent 3D energy controls with small, skew periodic repeats.

Each p-cell repeat supplies sums over parallel planes n·R = t mod p.
For prime p, two distinct residues share a plane for p+1 normal directions.
Backprojection therefore recovers all p³ residues without model information.
"""

import numpy as np

from mosaic._comparison import normals


def measure(backend, checkpoint, atoms, destination):
    """Save only native measurements. No IFC table or adapter is used here."""
    import hashlib
    import sys
    from pathlib import Path

    from mosaic._native import labels
    from validation.reference import MACE, NEQUIP, SEVENNET, load_native, skew_cell

    path = Path(checkpoint).expanduser()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        backend == "mace"
        and digest == "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"
    ):
        cutoff, depth = MACE[digest]
        p = 13
    elif backend == "sevennet" and digest in SEVENNET:
        cutoff, depth = SEVENNET[digest]
        if (cutoff, depth) != (5.0, 5):
            raise ValueError("use mosaic validate --method skew for this SevenNet architecture")
        p = 11
    elif backend == "nequip" and digest in NEQUIP:
        cutoff, depth = NEQUIP[digest]
        p = {2: 5, 4: 11, 6: 13}[depth]
    else:
        raise ValueError("unknown published model, use mosaic validate for custom weights")
    table = labels(atoms, cutoff, depth, (p, p, p))
    directions = normals(p)
    model = load_native(backend, path)
    data = []
    for k, direction in enumerate(directions, 1):
        data.append(skew_cell(backend, model, atoms, direction, p))
        if k % 20 == 0 or k == len(directions):
            print(f"Measured {k}/{len(directions)} native supercells", file=sys.stderr, flush=True)
    energy, forces, rows = map(np.stack, zip(*data, strict=True))
    with Path(destination).open("xb") as stream:
        np.savez_compressed(
            stream,
            sha256=digest,
            positions=atoms.positions,
            numbers=atoms.numbers,
            cell=atoms.cell.array,
            directions=directions,
            energy=energy,
            forces=forces,
            rows=rows,
            labels=np.array(sorted((*key, *r) for key, r in table.items()), dtype=np.int64),
        )
