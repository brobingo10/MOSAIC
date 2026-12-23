import importlib.util
import os
import unittest
from pathlib import Path

import numpy as np

from mosaic import Crystal, IFCs, calculate, mesh
from mosaic.ifc import THZ

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/la.ifc.npz"


def installed(*names):
    return all(importlib.util.find_spec(k) is not None for k in names)


@unittest.skipUnless(installed("torch", "ase"), "requires local extra")
class Local(unittest.TestCase):
    def test_full_cell_derivative(self):
        """Central rows of a 7-cell ring. No image planner or primitive adjoints."""
        import torch

        from examples.chain import chain, embedding, model, readout, update

        c = chain()
        fc = calculate(c, model())
        repeat = 7
        mid = repeat // 2
        x = torch.tensor(
            np.vstack([c.positions + t * c.cell[0] for t in range(repeat)]), requires_grad=True
        )
        length = torch.tensor(repeat * c.cell[0])
        h = embedding(torch.tensor(np.tile(c.numbers, repeat)))
        for f in (update, readout):
            hidden = []
            for i in range(len(x)):
                left, right = i - 1, (i + 1) % len(x)
                a = x[left] - x[i] - (length if i == 0 else 0.0)
                b = x[right] - x[i] + (length if right == 0 else 0.0)
                hidden.append(f(h[i], h[[left, right]], torch.stack([a, b])))
            h = torch.stack(hidden)
        energy = h.sum()
        self.assertAlmostEqual(energy.item() / repeat, fc.metadata["energy_eV"], places=13)
        (g,) = torch.autograd.grad(energy, x, create_graph=True)
        central = g[2 * mid : 2 * mid + 2]
        np.testing.assert_allclose(fc.forces, -central.detach().numpy(), atol=1e-13)
        rows = (
            torch.stack([torch.autograd.grad(u, x, retain_graph=True)[0] for u in central.ravel()])
            .numpy()
            .reshape(6, repeat, 6)
        )
        table = dict(zip(map(tuple, fc.R), fc.B))
        self.assertEqual(set(table), {(i, 0, 0) for i in range(-2, 3)})
        for t in range(repeat):
            block = table.get((t - mid, 0, 0), np.zeros((6, 6)))
            np.testing.assert_allclose(rows[:, t], block, atol=2.0e-13, rtol=0)

    def test_wrapping_and_ase(self):
        from examples.chain import chain, model

        c = chain()
        a = calculate(c.to_ase(), model())
        x = c.positions.copy()
        x[1] += c.cell[0] - c.cell[1]
        b = calculate(Crystal(c.cell, x, c.numbers, c.masses), model())
        q = [0.189, 0.051, 0.236]
        self.assertGreater(abs(a.hessian(q) - b.hessian(q)).max(), 0.01)
        np.testing.assert_allclose(
            a.hessian(q, gauge="position"), b.hessian(q, gauge="position"), rtol=0, atol=1e-12
        )
        atoms = c.to_ase()
        atoms.pbc[0] = False
        with self.assertRaises(ValueError):
            calculate(atoms, model())

    def test_ambiguous_cutoff(self):
        from examples.chain import chain, model

        c = chain()
        backend = model()
        backend.cutoff = float(np.linalg.norm(c.positions[1] - c.positions[0]))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            calculate(c, backend)


@unittest.skipUnless(installed("phonopy"), "requires phonopy extra")
class Interop(unittest.TestCase):
    def test_commensurate_and_off_mesh(self):
        from mosaic.phonopy import fold_to_phonopy

        fc = IFCs.load(EXAMPLE)
        shape = (2, 1, 4)
        ph = fold_to_phonopy(fc, shape)
        q = np.vstack([mesh(shape), [0.11, 0.13, 0.37]])
        result = ph.run_qpoints(q, with_dynamical_matrices=True)
        err = result.dynamical_matrices * THZ**2 - fc.dynamical_matrix(q, gauge="position")
        self.assertLess(abs(err[:-1]).max(), 1.0e-10)
        self.assertGreater(abs(err[-1]).max(), 1.0e-3)


@unittest.skipUnless(installed("tace", "matscipy", "torch", "ase"), "requires TACE extra")
class PinnedModel(unittest.TestCase):
    def test_plan_and_nan_guard(self):
        import torch

        from mosaic._support import Support
        from mosaic._tace.lifted import Accumulator
        from mosaic.tace import plan

        props = plan(IFCs.load(EXAMPLE).crystal)
        self.assertEqual(props["coord_pairs"], 36180)
        support = Support(1, np.array([0]), np.array([0]), np.array([[1, 0, 0]]), depth=5)
        a = Accumulator(support, "cpu")
        a.grid[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            a.finish()

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_TACE") == "1", "opt in to the real TACE build")
    def test_real_tace(self):
        from mosaic.tace import TACE

        fc = IFCs.load(EXAMPLE)
        actual = calculate(fc.crystal, TACE(os.environ["TACE_CHECKPOINT"], convention="legacy"))
        np.testing.assert_array_equal(fc.R, actual.R)
        np.testing.assert_allclose(fc.B, actual.B, rtol=0, atol=1e-10)
        np.testing.assert_allclose(fc.forces, actual.forces, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
