"""Independent full-cell autograd control for the supplied four-site La2IrPt example."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list

from mosaic import IFCs
from mosaic.tace import TACE


def candidates(atoms):
    """Use ASE edges and explicit tuples, without the backend's image planner."""
    src, dst, shift = neighbor_list("ijS", atoms, 6.0)
    adjacency = [[] for _ in atoms]
    for i, j, t in zip(src, dst, shift, strict=True):
        adjacency[i].append((int(j), *map(int, t)))
    labels = {}
    for i in range(len(atoms)):
        reached = {(i, 0, 0, 0)}
        for _ in range(10):
            reached |= {
                (j, a + x, b + y, c + z) for k, a, b, c in reached for j, x, y, z in adjacency[k]
            }
        for j, a, b, c in reached:
            key = i, j, c % 11
            if key in labels:
                raise ValueError("1 x 1 x 11 does not resolve these image labels")
            labels[key] = (a, b, c)
    return labels


def direct(model, atoms):
    """Differentiate all cell energies with respect to central coordinates and every site."""
    expanded = atoms.repeat((1, 1, 11))
    n = len(atoms)
    np.testing.assert_allclose(
        expanded.positions.reshape(11, n, 3),
        atoms.positions + np.arange(11)[:, None, None] * atoms.cell[2],
        rtol=0,
        atol=1e-12,
    )
    batch = model._batch(expanded)
    x = batch.positions.requires_grad_()
    net = model.model
    energy = net.readout_fn(batch, net.prepare_graph(batch))["energy"].sum()
    (grad,) = torch.autograd.grad(energy, x, create_graph=True)
    central = grad[:n].reshape(-1)
    rows = [
        torch.autograd.grad(g, x, retain_graph=k + 1 < len(central))[0].numpy()
        for k, g in enumerate(central)
    ]
    return np.asarray(rows).reshape(n, 3, 11, n, 3), -grad[:n].detach().numpy()


def check(fc, checkpoint):
    atoms = read(Path(__file__).resolve().parents[1] / "examples/la.extxyz")
    c = fc.crystal
    for x, y in (
        (atoms.cell.array, c.cell),
        (atoms.positions, c.positions),
        (atoms.numbers, c.numbers),
        (atoms.get_masses(), c.masses),
    ):
        np.testing.assert_array_equal(x, y)
    labels = candidates(atoms)
    from tace.utils.utils import torch_default_dtype

    convention = fc.metadata.get("convention", "legacy")
    with torch_default_dtype(torch.float64 if convention == "native" else torch.float32):
        rows, forces = direct(TACE(checkpoint, convention=convention), atoms)
    n = len(atoms)
    zero = np.zeros((3, 3))
    ref = {}
    unused_max = 0.0
    for i, j, k in np.ndindex(n, n, 11):
        block = rows[i, :, k, j, :]
        if (i, j, k) in labels:
            ref[i, j, *labels[i, j, k]] = block
        else:
            unused_max = max(unused_max, float(abs(block).max()))
    got = {
        (i, j, *r): b[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
        for r, b in zip(fc.R, fc.B, strict=True)
        for i, j in np.ndindex(n, n)
    }
    err = max(
        float(abs(ref.get(k, zero) - got.get(k, zero)).max()) for k in ref.keys() | got.keys()
    )
    force_err = float(abs(forces - fc.forces).max())
    waves = []
    for q in (
        [0.0, 0.0, 0.0],
        [1.0e-9, -3.0e-10, 7.0e-10],
        [np.sqrt(2) / 7, -np.pi / 13, 0.31687],
        [-0.09, 0.17, 0.51],
        [0.0, 0.375, 0.3125],
    ):
        h = np.zeros((3 * n, 3 * n), complex)
        for (i, j, *r), block in ref.items():
            h[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += block * np.exp(2j * np.pi * np.dot(r, q))
        waves.append({"q": q, "max_abs_eV_A2": float(abs(h - fc.hessian(q)).max())})
    tol = 1.0e-8
    if max(err, unused_max, force_err, *(v["max_abs_eV_A2"] for v in waves)) > tol:
        raise ValueError(f"reference disagreement {err}, {unused_max}, {force_err}, {waves}")
    return {
        "reference": "TACE autograd on all 44 atoms, 12 central rows, ASE ten-hop image map",
        "convention": fc.metadata["angular"],
        "checkpoint_sha256": fc.metadata["sha256"],
        "diagnostics": fc.diagnostics(),
        "candidates": len(labels),
        "all_cell_slots": 11 * n * n,
        "lost_nonzero_blocks": sum(bool(block.any()) and k not in got for k, block in ref.items()),
        "unused_slot_max_eV_A2": unused_max,
        "block_max_eV_A2": err,
        "force_max_eV_A": force_err,
        "waves": waves,
        "tolerance": tol,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ifc", type=Path)
    p.add_argument(
        "--checkpoint",
        default=os.environ.get("TACE_CHECKPOINT"),
        required="TACE_CHECKPOINT" not in os.environ,
    )
    args = p.parse_args()
    result = check(IFCs.load(args.ifc), args.checkpoint)
    result["ifc_sha256"] = hashlib.sha256(args.ifc.read_bytes()).hexdigest()
    print(json.dumps(result, allow_nan=False, indent=2))
