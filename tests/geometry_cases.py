import numpy as np
from ase import Atoms

import mosaic


def structure(label):
    if label == "wire":
        atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=[2.4375, 13, 13], pbc=True)
    elif label in ("tetra", "asym", "two"):
        xyz = 1.75 * np.array([[0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float)
        if label == "asym":
            xyz[-1] += [0.012, -0.031, 0.023]
        atoms = Atoms(
            "Si2C2" if label == "two" else "Si4", positions=xyz, cell=np.eye(3) * 14.0, pbc=True
        )
    elif label in ("zig", "zigwrap", "zigbreak", "bent", "bentwrap", "bentbreak"):
        # Deliberately noncollinear periodic two-atom network, including self images.
        a = 4.125 if label.startswith("bent") else 4.0
        x = [[0.0, 0.0, 0.0], [a / 2, 1.25, 0.625]]
        atoms = Atoms("Si2", positions=x, cell=[a, 13.0, 13.0], pbc=True)
        if label.endswith("wrap"):
            atoms.positions[1] += [a, 0.0, 0.0]
        if label.endswith("break"):
            atoms.positions[1] += [0.023, -0.031, 0.013]
    elif label in (
        "diamond",
        "skew",
        "near",
        "tight",
        "binary",
        "wrapped",
        "shear",
        "subtle",
        "medium",
        "ultratight",
    ):
        a = {"tight": 2.75, "ultratight": 2.5, "medium": 3.5}.get(label, 4.375)
        cell = a * (1 - np.eye(3))
        pos = np.array([[0.0, 0.0, 0.0], [a / 2] * 3])
        atoms = Atoms("GaAs" if label == "binary" else "Si2", positions=pos, cell=cell, pbc=True)
        if label in ("skew", "near"):
            w = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]])
            offsets = np.array([[-1, 0, 0], [0, 1, -1], [1, 0, 1], [0, 0, 0]]) @ w
            offsets[[0, 2], 0] += 1
            x = pos[[1, 0, 0, 1]] + offsets @ cell
            if label == "near":
                x[-1, 0] = np.nextafter(x[-1, 0], np.inf)
            atoms = Atoms("Si4", positions=x, cell=w @ cell, pbc=True)
            atoms[0].mass += 0.25
        if label in ("wrapped", "shear"):
            atoms.positions[1] += np.array([1, -1, 1]) @ cell
        if label == "shear":
            atoms.cell = np.array([[0, 1, 0], [1, -1, 0], [0, 0, -1]]) @ cell
        if label == "subtle":
            atoms.positions[1, 0] = np.nextafter(atoms.positions[1, 0], np.inf)
    elif label in ("bcc", "salt", "broken", "turn"):
        cell = (
            np.array([[3.0, 4.0, 0.0], [-4.0, 3.0, 0.0], [0.0, 0.0, 5.0]]) * 0.8125
            if label == "turn"
            else np.eye(3) * 4.125
        )
        pos = np.array([[0.0, 0.0, 0.0], np.full(3, 0.5) @ cell])
        atoms = Atoms("Fe2" if label == "bcc" else "CsCl", positions=pos, cell=cell, pbc=True)
        if label == "broken":
            atoms.positions[1] += [0.013, -0.028, 0.007]
    elif label == "weak":
        atoms = Atoms(
            "Cu",
            positions=[[0.0, 0.0, 0.0]],
            cell=[[3.125, 0.4375, 0.0], [0.0, 3.375, 0.0], [0.0, 0.0, 3.5]],
            pbc=True,
        )
    elif label == "cube":
        atoms = Atoms("Cu", positions=[[0.0, 0.0, 0.0]], cell=np.eye(3) * 3.75, pbc=True)
    else:
        raise ValueError(label)
    return mosaic.Crystal.from_ase(atoms)
