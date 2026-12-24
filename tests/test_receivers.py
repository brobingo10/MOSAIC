"""Direct, projected, grouped and edge derivatives for the same user modules."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaic import Crystal, calculate, load_backend, plan, validate

GRAPH = all(importlib.util.find_spec(pkg) for pkg in ("torch", "ase", "matscipy"))
if GRAPH:
    import torch

    from examples.receiver_energy import Step, example
    from mosaic.graph import receiver_model, save_graph


def irregular():
    # Several distinct degrees including zero, a directed cut,
    # and more receivers than one group.
    positions = [
        [0.5, 0.1, 0.2],
        [1.3, 1.87, -0.2],
        [0.3, 2.91, 0.7],
        [1.1, 4.4, 0.23],
        [0.2, 6.4, 0.12],
        [1.3, 7.6, 0.23],
        [0.48, 9.4, 0.5],
        [1.3, 11.38, 0.8],
        [1.0, 13.5, 0.4],
        [1.3, 19.0, 3.0],
    ]
    return Crystal(
        [[2.88, 0.17, 0.04], [0.3, 26, 0.07], [0.2, -0.11, 11]],
        positions,
        [6, 14] * 5,
        [12, 28] * 5,
    )


@unittest.skipUnless(GRAPH, "requires graph extra")
class Receivers(unittest.TestCase):
    def assert_all_modes(self, model, crystal):
        fc = calculate(crystal, model=model, engine="graph", tile=3)
        self.assertTrue(validate(crystal, model=model, engine="graph")["passed"])
        for engine in ("auto", "projected", "grouped", "edge"):
            with self.subTest(engine=engine):
                b = load_backend(model=model, engine=engine, row_batch=2, tile=1)
                options = plan(crystal, b)
                other = calculate(crystal, b)
                self.assertEqual(other.metadata["engine"], options["engine"])
                np.testing.assert_array_equal(fc.R, other.R)
                np.testing.assert_allclose(fc.B, other.B, atol=1e-12, rtol=0)
                np.testing.assert_allclose(fc.forces, other.forces, atol=1e-12, rtol=0)
                self.assertAlmostEqual(
                    fc.metadata["energy_eV"], other.metadata["energy_eV"], places=12
                )

    def test_uneven_degrees_and_residual(self):
        c = irregular()
        self.assertEqual(plan(c, model=example())["engine"], "edge")
        self.assertEqual(plan(c, model=example(), engine="grouped")["receiver_group"], 8)
        self.assert_all_modes(example(), c)
        self.assert_all_modes(
            example(),
            Crystal(
                np.diag([1.85, 7.0, 7.0]),
                [[0.21, 0.1, 0.0]],
                [6],
                [12],
            ),
        )

    def test_shared_weights_serialization(self):
        with tempfile.TemporaryDirectory() as d:
            net = example()
            path = Path(d) / "record"
            report = save_graph(net, path)
            self.assertLess(max(report["max_abs"].values()), 1e-12)
            fc = calculate(irregular(), checkpoint=path, sha256=report["sha256"])
            self.assertEqual(fc.metadata["engine"], "edge")
            self.assertEqual(fc.metadata["tangent_layers"], 2)
            np.testing.assert_allclose(
                fc.B, calculate(irregular(), model=net).B, atol=1e-13, rtol=0
            )
            self.assertTrue(validate(fc, checkpoint=path, sha256=report["sha256"])["passed"])

    def test_tangent_action(self):
        from examples.receiver_energy import FastStep

        class Wrong(FastStep):
            def mosaic_tangent(self, types, t, edges, r):
                local, bond = super().mosaic_tangent(types, t, edges, r)
                return local, -bond

        class Misaligned(FastStep):
            def mosaic_tangent(self, types, t, edges, r):
                local, bond = super().mosaic_tangent(types, t, edges, r)
                return local[:1], bond

        for cls in (Wrong, Misaligned):
            model = receiver_model(
                torch.nn.Embedding(2, 5),
                [Step(), cls(final=True)],
                atomic_numbers=[6, 14],
                cutoff_A=2.65,
                affine_messages=True,
            )
            with self.assertRaisesRegex(ValueError, "tangent action"):
                calculate(irregular(), model=model, engine="edge")

    def test_dense_site_projections(self):
        # The skew two-dimensional lattice grows the last two supports
        # beyond 48 images. Check both local matrices and directional VJPs.
        c = Crystal(
            [[1.73, 0.11, 0.0], [0.14, 1.78, 0.12], [0.1, -0.1, 9.0]],
            [[0.0, 0.0, 0.0], [0.86, 0.89, 0.37]],
            [6, 14],
            [12, 28],
        )
        from examples.receiver_energy import FastStep

        for width, cls in ((5, Step), (128, Step), (5, FastStep), (128, FastStep)):
            with self.subTest(width=width, cls=cls), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(312)
                steps = [cls(), cls(final=True)]
                for step in steps:
                    step.self_connection = torch.nn.Linear(width, width)
                model = receiver_model(
                    torch.nn.Embedding(2, width),
                    [steps[0]] * 3 + [steps[1]],
                    atomic_numbers=[14, 6],
                    cutoff_A=2.65,
                    pair_cutoffs=[(14, 6, 2.05)],
                    affine_messages=True,
                )
                net = load_backend(model, engine="edge", tile=11, row_batch=7)
                support = plan(c, net)["per_site_max"]
                self.assertGreater(support[-2], 48)
                self.assertEqual(3 * support[-2] < 2 * width, width == 128)
                expected = calculate(c, model=model, engine="graph")
                result = calculate(c, net)
                self.assertEqual(result.metadata["tangent_layers"], 3 if cls == FastStep else 0)
                np.testing.assert_array_equal(result.R, expected.R)
                np.testing.assert_allclose(result.B, expected.B, atol=2e-11, rtol=0)
                np.testing.assert_allclose(result.forces, expected.forces, atol=2e-11, rtol=0)

    def test_large_sender_reuse(self):
        from types import SimpleNamespace

        from mosaic._edge import _mixed

        rng = torch.Generator().manual_seed(183)
        src = torch.randint(0, 7, (170,), generator=rng)
        prev = torch.randn((7, 273, 96), dtype=torch.float64, generator=rng)
        partial = torch.randn((len(src), 3, 96), dtype=torch.float64, generator=rng)
        self.assertGreater(len(src) * prev[0].numel(), 2**22)
        result = _mixed(partial, prev, src, SimpleNamespace(src=src.numpy()))
        expected = torch.stack([x @ prev[i].T for x, i in zip(partial, src, strict=True)])
        torch.testing.assert_close(result, expected, atol=2e-12, rtol=0)

    def test_purely_linear_and_additive_geometry(self):
        class Linear(Step):
            def pre(self, types, h, edge, r):
                i, j = edge
                msg = h[j] * 0.1 + (r[:, :1] * (1 + types[j, None]))
                return h.index_add(0, i, msg), None

            def finish(self, types, z, old):
                return z.sum(1, keepdim=True) if self.final else z

        for last in [Linear(final=True), Step(final=True)]:
            model = receiver_model(
                torch.nn.Embedding(2, 5),
                [Linear(), Linear(), last],
                atomic_numbers=[6, 14],
                cutoff_A=2.65,
                affine_messages=True,
            )
            self.assert_all_modes(model, irregular())

    def test_reject_bad_receiver_program(self):
        with self.assertRaisesRegex(ValueError, "PyTorch modules"):
            receiver_model(None, [Step()], atomic_numbers=[6], cutoff_A=2.0)
        with self.assertRaisesRegex(ValueError, "affine"):
            load_backend(
                model=receiver_model(
                    torch.nn.Embedding(2, 5),
                    [torch.nn.Identity()],
                    atomic_numbers=[6],
                    cutoff_A=2.0,
                    affine_messages=True,
                )
            )
        with self.assertRaisesRegex(ValueError, "requires"):
            net = example()
            net.mosaic_spec["affine_messages"] = False
            load_backend(model=net, engine="edge")
