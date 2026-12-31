"""Small counterexamples for geometry and host planning, independent of checkpoints."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

if not find_spec("ase") or not find_spec("matscipy"):
    raise unittest.SkipTest("requires ASE and matscipy")

import numpy as np
from ase import Atoms

from mosaic import Crystal
from mosaic._accelerate import Unsupported, receivers
from mosaic._accelerate.symmetry import Group
from mosaic._support import periodic_graph


class Geometry(unittest.TestCase):
    def test_tace_cap_applies_to_each_graph(self):
        from mosaic.tace import TACE

        net = TACE.__new__(TACE)
        net.model = SimpleNamespace(
            get_torch_element=lambda: SimpleNamespace(zs=[29]), get_max_neighbors=lambda: 2
        )
        net.max_neighbors = 2
        atoms = Atoms("Cu", cell=[4.0, 16.0, 17.0], pbc=True)
        self.assertEqual(net._support(Crystal.from_ase(atoms))[0].degree, 2)
        atoms.set_cell([2.5, 16.0, 17.0])
        with self.assertRaisesRegex(ValueError, "max_neighbors"):
            net._support(Crystal.from_ase(atoms))

    def test_sheared_image_labels(self):
        cell = 4 * np.eye(3)
        change = np.array([[1, 10, 0], [0, 1, 0], [0, 0, 1]])
        atoms = Atoms("Si", cell=change @ cell, pbc=True)
        _, _, shifts, gap = periodic_graph(atoms, 4.1)
        axes = np.eye(3, dtype=np.int64)
        self.assertCountEqual(map(tuple, shifts @ change), map(tuple, np.vstack([axes, -axes])))
        self.assertAlmostEqual(gap, 0.1)
        np.testing.assert_array_equal(atoms.cell, change @ cell)
        with self.assertRaisesRegex(ValueError, "neighbor at the cutoff"):
            periodic_graph(atoms, 4.0)
        atoms.set_cell([0.1, 4.0, 4.0])
        with self.assertRaisesRegex(ValueError, "ill-conditioned"):
            periodic_graph(atoms, 4.1)

    def test_search_prices_rare_anchor_and_normalizes_translations(self):
        n = 129
        a = Atoms(
            "H128He",
            positions=np.arange(n)[:, None] * [1.0, 0, 0],
            cell=[n, n + 1, n + 2],
            pbc=True,
        )
        c = Crystal.from_ase(a)
        for kind in ("signs", "metric"):
            group = Group(c, kind)
            self.assertGreater(group.order, 1)
            self.assertTrue(np.all(group.b[:, 0] == 0))
        with self.assertRaisesRegex(Unsupported, "search budget"):
            Group(c, "signs", sign_checks=8 * n - 1)


@unittest.skipUnless(find_spec("torch"), "requires torch")
class ReceiverBudget(unittest.TestCase):
    def test_constant_modality_affects_values_and_has_zero_tangent(self):
        import torch

        from mosaic.gpu._affine import Layer

        op = Layer.__new__(Layer)
        op.step = SimpleNamespace(modal=1)
        op.endpoint = SimpleNamespace(denominator=2.0, down_tail=2, up_tail=2, norm=None)
        op.post = op.up = lambda t: t
        op.scale = 1.0
        x = torch.tensor([[4.0]], dtype=torch.float64)
        self.assertEqual(op.lift(x, torch.tensor([0])).tolist(), [[4.0, 0.0, 1.0]])
        self.assertEqual(op.down(x, primal=True).tolist(), [[2.0, 0.0, 1.0]])
        self.assertEqual(op.lift(x.unsqueeze(0)).tolist(), [[[4.0, 0.0, 0.0]]])
        self.assertEqual(op.down(x).tolist(), [[2.0, 0.0, 0.0]])

    def test_cpu_and_gpu_fit_sorted_only(self):
        from mosaic.gpu import _scatter
        from tests.test_receiver_work import neighborhood

        p = neighborhood(45)
        _, last, _, common = receivers.sizes(p)
        small = common + 24 * p.total[-1]
        self.assertTrue(receivers.dense(p))
        self.assertLess(small, common + 4 * p.n * p.N)
        e = len(p.src)
        scratch = 2 * (8 * ((p.n + e) * max(p.counts[-2]) + e) + 16 * last)
        self.assertEqual(
            receivers.choice(p, cpu=True, limit=small + scratch), (small + scratch, False)
        )
        with self.assertRaises(Unsupported):
            receivers.choice(p, cpu=True, limit=small + scratch - 1)
        info = {"host_table_bytes": 29, "host_limit_bytes": 29 + small}
        _, price, _, dense, build = _scatter.plan(p, info)
        self.assertEqual((price, dense), (small, False))
        with patch.object(receivers, "lookup", wraps=receivers.lookup) as lookup:
            first, second = build(p, "cpu")
            self.assertFalse(lookup.call_args.args[-1])
            self.assertEqual(first.n, second.n)
        info["host_limit_bytes"] -= 1
        with self.assertRaises(Unsupported):
            _scatter.plan(p, info)


@unittest.skipUnless(find_spec("mace") and find_spec("e3nn"), "requires MACE")
class SelectedHead(unittest.TestCase):
    def make(self, density):
        import torch

        from tests._models import architecture

        with torch.serialization.safe_globals([slice]):
            from mace import modules

        return architecture(
            3,
            interaction_cls_first=modules.RealAgnosticDensityInteractionBlock
            if density
            else modules.RealAgnosticResidualInteractionBlock,
            interaction_cls=modules.RealAgnosticDensityResidualInteractionBlock
            if density
            else modules.RealAgnosticResidualInteractionBlock,
            pair_repulsion=density,
            atomic_energies=np.array([[0.3, -0.5], [0.8, 1.0]]),
            atomic_inter_scale=[1.25, 0.75],
            atomic_inter_shift=[0.1, -0.1],
        )[0]

    def compare(self, left, right):
        np.testing.assert_array_equal(left.R, right.R)
        np.testing.assert_allclose(left.B, right.B, rtol=0, atol=1e-10)
        np.testing.assert_allclose(left.forces, right.forces, rtol=0, atol=1e-10)
        self.assertAlmostEqual(left.metadata["energy_eV"], right.metadata["energy_eV"], places=10)

    def test_rows_and_shared_tape(self):
        import mosaic

        model = self.make(False)
        atoms = Atoms("SiC", positions=[[0, 0, 0], [1.75, 0, 0]], cell=[4, 8, 9], pbc=True)
        tables = []

        def backend(head, mode, engine="auto"):
            return mosaic.load_backend(model=model, head=head, acceleration=mode, engine=engine)

        for head in model.heads:
            reference = mosaic.calculate(atoms, backend(head, "off", "graph"))
            for mode in ("auto", "rows"):
                result = mosaic.calculate(atoms, backend(head, mode))
                self.assertEqual(result.metadata["acceleration_status"], "selected")
                self.compare(result, reference)
            tables.append(result.B)
        self.assertGreater(np.max(abs(tables[0] - tables[1])), 1e-6)
        grouped = mosaic.load_backend(
            "mace", model=model, head="1", engine="graph", acceleration="rows", row_batch=2
        )
        result = mosaic.calculate(atoms, grouped)
        self.assertEqual(result.metadata["probe_batch"], 2)
        self.compare(result, reference)
        atoms += Atoms("C", positions=[[0, 4, 0]])
        self.compare(
            mosaic.calculate(atoms, grouped),
            mosaic.calculate(atoms, backend("1", "off", "graph")),
        )

    def plain(self):
        import torch

        from tests._models import architecture

        with torch.serialization.safe_globals([slice]):
            from mace import modules

        return architecture(
            3,
            plain=True,
            use_last_readout_only=True,
            use_agnostic_product=True,
            interaction_cls_first=modules.RealAgnosticInteractionBlock,
            interaction_cls=modules.RealAgnosticInteractionBlock,
        )[0]

    def test_unscaled_single_readout(self):
        import mosaic

        model = self.plain()
        a = Atoms("SiC", positions=[[0, 0, 0], [1.75, 0, 0]], cell=[4, 8, 9], pbc=True)
        expected = mosaic.calculate(a, model=model, head="1", engine="graph", acceleration="off")
        result = mosaic.calculate(a, model=model, head="1")
        self.assertEqual(result.metadata["acceleration_status"], "selected")
        self.compare(result, expected)

    def test_cached_density_second_head(self):
        import mosaic
        from mosaic.incremental import IFCCache

        model = self.make(True)
        net = mosaic.load_backend(model=model, head="1", engine="auto")
        control = mosaic.load_backend(model=model, head="1", engine="graph", acceleration="off")
        atoms = Atoms(
            "SiC" * 5, positions=np.arange(10)[:, None] * [1.75, 0, 0], cell=[17.5, 8, 9], pbc=True
        )
        cache = IFCCache(net, max_fraction=1, strict=True)
        for delta in (0, 0.125):
            atoms.positions[3, 1] += delta
            self.compare(mosaic.calculate(atoms, cache), mosaic.calculate(atoms, control))
