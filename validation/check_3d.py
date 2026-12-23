"""Non-equilibrium 3D Si test with four distinct periodic copies of the same sender."""

import json
import os

import numpy as np
import torch
from ase import Atoms

from mosaic import calculate, mesh
from mosaic.tace import TACE


def check(checkpoint):
    # Expanded diamond geometry, perturbed to break degeneracies. This is a
    # numerical test of the image convention, not a materials prediction.
    a = 4.4
    atoms = Atoms(
        "Si2",
        positions=[[0, 0, 0], [2.23, 2.18, 2.21]],
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
        pbc=True,
    )
    model = TACE(checkpoint, tile=16, convention="legacy")
    fc = calculate(atoms, model)
    repeats = (3, 2, 1)
    sc = atoms.repeat(repeats)
    b = model._batch(sc)
    x = b.positions.requires_grad_()
    net = model.model
    energy = net.readout_fn(b, net.prepare_graph(b))["energy"].sum()
    (first,) = torch.autograd.grad(energy, x, create_graph=True)
    central = first[:2].flatten()
    rows = [
        torch.autograd.grad(g, x, retain_graph=i + 1 < len(central))[0].numpy()
        for i, g in enumerate(central)
    ]
    h = np.stack(rows).reshape(6, -1, 6)
    translations = np.indices(repeats).reshape(3, -1).T
    q = mesh(repeats)
    reference = np.einsum("atb,qt->qab", h, np.exp(2j * np.pi * (q @ translations.T)))
    error = float(abs(reference - fc.hessian(q)).max())
    reverse = float(abs(reference - fc.hessian(-q)).max())
    if error > 1e-8 or reverse < 1e-5 or np.linalg.matrix_rank(fc.R) != 3:
        raise ValueError(f"3D image or phase check failed {error}, {reverse}")
    shifted = atoms.copy()
    shifted.positions[1] += atoms.cell[1] - atoms.cell[2]
    other = calculate(shifted, model)
    generic = [[0.213, -0.084, 0.319], [0.001, 0.002, 0.003]]
    delta = fc.hessian(generic, gauge="position") - other.hessian(generic, gauge="position")
    wrap = float(abs(delta).max())
    if wrap > 1.0e-8:
        raise ValueError(f"relabeling a basis atom changed the result by {wrap}")
    return {
        "case": "distorted expanded diamond Si, unrelaxed",
        "repeats": repeats,
        "commensurate_points": len(q),
        "direct_max_eV_A2": error,
        "reversed_phase_control_eV_A2": reverse,
        "position_gauge_wrap_max_eV_A2": wrap,
        "diagnostics": fc.diagnostics(),
        "plan": fc.metadata["plan"],
    }


if __name__ == "__main__":
    print(json.dumps(check(os.environ["TACE_CHECKPOINT"]), indent=2, allow_nan=False))
