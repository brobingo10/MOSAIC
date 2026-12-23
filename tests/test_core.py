import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaic import Crystal, IFCs, calculate, mesh, path
from mosaic.cli import main
from mosaic.ifc import THZ

HERE = Path(__file__).resolve().parents[1]
EXAMPLE = HERE / "examples/la.ifc.npz"


def springs():
    c = Crystal(np.eye(3), [[0.0, 0.0, 0.0]], [6], [12.0])
    k = np.diag([-1.0, 2.0, 4.0])
    return IFCs(c, [[0, 0, 0], [1, 0, 0], [-1, 0, 0]], [2 * k, -k, -k])


class Core(unittest.TestCase):
    def test_block_exchange(self):
        a = IFCs.load(EXAMPLE)
        items = list(a.iter_blocks())
        b = IFCs.from_blocks(a.crystal, reversed(items))
        np.testing.assert_array_equal(a.R, b.R)
        np.testing.assert_array_equal(a.B, b.B)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            IFCs.from_blocks(a.crystal, items + items[:1])
        with self.assertRaisesRegex(ValueError, "site"):
            IFCs.from_blocks(a.crystal, [(-1, 0, (0, 0, 0), np.eye(3))])

    def test_analytic_chain(self):
        fc = springs()
        q = np.array([0.0, 1.0e-11, 0.123, 0.25, 0.5, 2.3])
        points = np.column_stack((q, q * 0, q * 0))
        actual = fc.frequencies(points, batch=2)
        expected = (
            (2 * THZ / np.sqrt(12)) * np.abs(np.sin(np.pi * q[:, None])) * [-1, np.sqrt(2), 2]
        )
        # Cancellation makes frequencies extremely close to Gamma poorly conditioned.
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
        self.assertEqual(fc.asr, 0.0)
        self.assertEqual(fc.modes([0, 0, 0])[1].shape, (3, 3))

    def test_phase_and_gauge(self):
        fc = IFCs.load(EXAMPLE)
        q = np.array([0.1428571, 0.09123, -0.241])
        h = fc.hessian(q)
        self.assertGreater(abs(h.imag).max(), 0.1)
        np.testing.assert_allclose(fc.hessian(-q), h.conj(), atol=1e-12)
        np.testing.assert_allclose(fc.hessian(q + [1, 0, -2]), h, atol=1e-12)
        c = fc.crystal
        frac = np.linalg.solve(c.cell.T, c.positions.T).T
        pos = np.zeros_like(h)
        for i, j in np.ndindex(len(c), len(c)):
            phases = np.exp(2j * np.pi * ((fc.R + frac[j] - frac[i]) @ q))
            sl = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
            pos[sl] = np.einsum("t,tij->ij", phases, fc.B[(slice(None), *sl)])
        np.testing.assert_allclose(fc.hessian(q, gauge="position"), pos, atol=1e-12)

    def test_eigenvectors(self):
        fc = IFCs.load(EXAMPLE)
        waves = np.array([[0.001, 0.03, -0.8], [0, 0.375, 0.3125]])
        for gauge in ("cell", "position"):
            w, vec = fc.modes(waves, gauge=gauge)
            d = fc.dynamical_matrix(waves, gauge=gauge)
            np.testing.assert_allclose(d @ vec, vec * (w * abs(w))[:, None, :], atol=1e-12)
            self.assertAlmostEqual(w[1, 0], -0.10334163625515, places=10)
        self.assertEqual(fc.frequencies(waves[1]).shape, (12,))

    def test_mesh_alias_and_shapes(self):
        fc = IFCs.load(EXAMPLE)
        for shape in ((1, 2, 1), (3, 5, 4), (4, 3, 6)):
            x = fc.frequencies(mesh(shape).reshape(*shape, 3), batch=3)
            y = fc.mesh_frequencies(shape, batch=7)
            self.assertEqual(x.shape, (*shape, 12))
            np.testing.assert_allclose((x * abs(x)).reshape(-1, 12), y * abs(y), atol=2e-12)
        points = path([[0.0, 0.0, 0.0], [0.5, 0, 0], [0.25, 0.1, 0]], 5)
        self.assertEqual(len(points), 11)
        np.testing.assert_array_equal(points[5], [0.5, 0, 0])
        np.testing.assert_array_equal(points[-1], [0.25, 0.1, 0])

    def test_archive_roundtrip_and_immutability(self):
        fc = IFCs.load(EXAMPLE)
        with tempfile.TemporaryDirectory() as d:
            save = Path(d) / "example.npz"
            fc.save(save)
            with self.assertRaises(FileExistsError):
                fc.save(save)
            other = IFCs.load(save)
            self.assertEqual(fc.metadata, other.metadata)
            np.testing.assert_array_equal(other.B, fc.B)
            np.testing.assert_array_equal(other.forces, fc.forces)
            with self.assertRaises(ValueError):
                other.R[0, 0] = 7
            bad = Path(d) / "bad.npz"
            np.savez(bad, format="mosaic.ifc/999")
            with self.assertRaises(ValueError):
                IFCs.load(bad)

    def test_invalid_inputs(self):
        fc = springs()
        for q in ([], [0, 0], [1j, 0, 0], [float("nan"), 0, 0]):
            with self.assertRaises(ValueError):
                fc.hessian(q)
        for r in (fc.R * 0.5, np.zeros_like(fc.R), fc.R + 1):
            with self.assertRaises(ValueError):
                IFCs(fc.crystal, r, fc.B)
        for a in (np.nan, np.inf, 0.1):
            b = fc.B.copy()
            b[0, 1, 1] = a
            with self.assertRaises(ValueError):
                IFCs(fc.crystal, fc.R, b)
        with self.assertRaises(ValueError):
            Crystal(np.eye(3), [[0.0, 0.0, 0.0]], [6], [-1.0])
        with self.assertRaises(ValueError):
            mesh([1, 3, 0])
        with self.assertRaises(ValueError):
            fc.frequencies([0, 0, 0], batch=0)

    def test_backend_contract(self):
        class Wrong:
            def build(self, crystal):
                return springs()

        with self.assertRaisesRegex(ValueError, "changed"):
            calculate(IFCs.load(EXAMPLE).crystal, Wrong())

    def test_cli(self):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            main(["inspect", str(EXAMPLE)])
        self.assertEqual(json.loads(stream.getvalue())["atoms"], 4)
        for args, rows in (
            (["--q", "0", "0", "0", "--q", "0", ".375", ".3125", "--intervals", "8"], 9),
            (["--mesh", "2", "3", "4"], 24),
        ):
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                main(["phonons", str(EXAMPLE), *args])
            values = np.loadtxt(io.StringIO(stream.getvalue()), delimiter=",", skiprows=1)
            self.assertEqual(values.shape, (rows, 15))
            self.assertTrue(np.all(np.diff(values[:, 3:], axis=1) >= 0))


if __name__ == "__main__":
    unittest.main()
