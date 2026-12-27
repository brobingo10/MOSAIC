"""Non-symmetric bilinear product with zero fixed axes and signed labels."""

import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ["torch", "ase"]):
    raise unittest.SkipTest("requires torch, ase")

import numpy as np
import torch

from mosaic._accelerate.images import InvariantRows
from mosaic._accelerate.invariant_product import allowance, contract
from mosaic._accelerate.symmetry import Group
from mosaic._images import ImageAccumulator
from mosaic._support import Support, periodic_graph
from tests.geometry_cases import structure


class ScalarColumns(unittest.TestCase):
    def test_bilinear(self):
        rng = np.random.default_rng(854)
        for label in ("diamond", "bent", "wire", "weak", "cube", "turn", "shear", "two"):
            with self.subTest(label=label):
                c = structure(label)
                g = Group(c)
                i, j, s, _ = periodic_graph(c.to_ase(), 4.5)
                p = Support(len(c), j, i, -s, 2)
                for root in g.rep:
                    labels = p.orders[2][root]
                    orbit = InvariantRows(p, g, root, labels, g.stabilizer[root], {})
                    if not 0 < orbit.width < 3 * len(labels):
                        continue
                    self.assertEqual(allowance(orbit, 19, 1, audit=True), 0)
                    self.assertGreater(allowance(orbit, 19, 2**24, audit=True), 0)
                    H, V = torch.as_tensor(rng.normal(size=(2, orbit.width, 19)))
                    U = orbit.expand(V)
                    ref = ImageAccumulator(p, torch.device("cpu"))
                    orbit.contract(ref, labels, H, U, 3)
                    for tile in (1, 4, 40):
                        acc = ImageAccumulator(p, torch.device("cpu"))
                        diff = contract(acc, labels, orbit, H, V, 3, tile, original=U)
                        self.assertLess(diff, 1e-11)
                        torch.testing.assert_close(acc.grid, ref.grid, atol=5e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
