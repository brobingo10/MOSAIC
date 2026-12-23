"""Optional one-way export to a finite Phonopy cell."""

import numpy as np

from .ifc import IFCs, _integer


def fold_to_phonopy(fc: IFCs, repeats):
    """Return a Phonopy object with compact folded FCs for a diagonal supercell.

    Exact phases are guaranteed only for q * repeats integral. Use the original
    MOSAIC object to evaluate arbitrary q. The export discards image information.
    """
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    d = _integer(repeats, "repeats")
    if d.shape != (3,) or min(d) < 1:
        raise ValueError("expected three positive repeats")
    c = fc.crystal
    n = len(c)
    atom = PhonopyAtoms(numbers=c.numbers, masses=c.masses, cell=c.cell, positions=c.positions)
    phonon = Phonopy(atom, supercell_matrix=np.diag(d), primitive_matrix="P", is_symmetry=False)
    sc = phonon.supercell
    # Recover the unwrapped input site and integer shift of every actual Phonopy
    # slot, including the origin chosen for each compact row. Do not assume order.
    sites = []
    shifts = []
    inv = np.linalg.inv(c.cell)
    for z, pos in zip(sc.numbers, sc.positions, strict=True):
        delta = (pos - c.positions) @ inv
        hit = np.flatnonzero((c.numbers == z) & (abs(delta - np.rint(delta)).max(axis=1) < 1e-7))
        if len(hit) != 1:
            raise ValueError("ambiguous Phonopy to input site mapping")
        sites.append(hit[0])
        shifts.append(np.rint(delta[hit[0]]).astype(np.int64))
    slots = {(j, *(t % d)): k for k, (j, t) in enumerate(zip(sites, shifts, strict=True))}
    if len(slots) != len(sc) or len(phonon.primitive) != n:
        raise ValueError("unexpected Phonopy cell map")
    b = fc.B.reshape(-1, n, 3, n, 3)
    folded = np.zeros((n, len(sc), 3, 3))
    for a, p in enumerate(phonon.primitive.p2s_map):
        i = sites[p]
        targets = (fc.R + shifts[p]) % d
        for j in range(n):
            cols = [slots[j, *r] for r in targets]
            np.add.at(folded[a], cols, b[:, i, :, j, :])
    phonon.force_constants = folded
    return phonon
