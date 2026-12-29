"""Tests for the whole-energy interface, portable programs and strict state transfer."""

import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import Crystal, calculate, convert_model, identify, load_backend, plan, validate
from mosaic.cli import main

TORCH = importlib.util.find_spec("torch")
GRAPH = TORCH and importlib.util.find_spec("ase") and importlib.util.find_spec("matscipy")
if TORCH:
    import torch

    from examples.graph_energy import SiteEnergy


def _cli(*args):
    with redirect_stdout(io.StringIO()) as stream:
        main(list(map(str, args)))
    return json.loads(stream.getvalue())


def _crystal():
    return Crystal(
        [[3.8, 0.16, -0.14], [0.4, 8.5, 0.1], [0.2, -0.1, 9]],
        [[0.04, 0.17, 0.02], [1.78, -0.17, 0.17], [1.85, 2.12, 0.48]],
        [6, 14, 6],
        [12, 28, 12],
    )


@unittest.skipUnless(
    importlib.util.find_spec("ase") and importlib.util.find_spec("matscipy"),
    "requires ASE and matscipy",
)
class Cutoff(unittest.TestCase):
    def test_boundary_and_nearby_images(self):
        from ase import Atoms

        from mosaic._support import periodic_graph

        atoms = Atoms("SiC", positions=[[0, 0, 0], [8, 0, 0]], cell=[10] * 3, pbc=True)
        # Only the C -> Si direction has the shorter cutoff.
        limits = np.full((119, 119), 3.0)
        limits[6, 14] = 2.0
        for cutoff, pairs in [(2.0, None), (3.0, limits)]:
            for delta in [0.0, -5e-9, 5e-9, -2e-8, 2e-8]:
                with self.subTest(cutoff=cutoff, delta=delta):
                    atoms.positions[1, 0] = 8.0 - delta
                    distance = 10.0 - atoms.positions[1, 0]
                    if abs(delta) <= 1e-8:
                        with self.assertRaisesRegex(ValueError, "fixed-graph") as caught:
                            periodic_graph(atoms, cutoff, pair_cutoffs=pairs)
                        message = str(caught.exception)
                        forward = "atoms 0 -> 1, image shift=(-1, 0, 0)"
                        reverse = "atoms 1 -> 0, image shift=(1, 0, 0)"
                        self.assertTrue(
                            reverse in message or (pairs is None and forward in message)
                        )
                        self.assertIn(f"distance={distance} Å, cutoff=2.0 Å", message)
                        self.assertIn(f"absolute gap={abs(distance - 2.0)} Å", message)
                    else:
                        i, j, _, gap = periodic_graph(atoms, cutoff, pair_cutoffs=pairs)
                        self.assertAlmostEqual(gap, abs(delta), places=14)
                        edges = {(0, 1), (1, 0)} if delta < 0 else set()
                        if pairs is not None:
                            edges.add((0, 1))
                        self.assertEqual(set(zip(i, j)), edges)


@unittest.skipUnless(GRAPH, "requires graph extra")
class SiteEnergies(unittest.TestCase):
    def setUp(self):
        self.crystal = _crystal()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "weights.unknown"

    def test_whole_graph(self):
        from tests._compare import wrap_test

        model = SiteEnergy().float().train()
        self.assertEqual(identify(model=model)["backend"], "graph")
        net = load_backend(model=model)
        self.assertTrue(model.training)
        self.assertTrue(model.scale.requires_grad)
        self.assertEqual(model.scale.dtype, torch.float32)
        self.assertFalse(net.model.training)
        self.assertFalse(net.model.scale.requires_grad)
        self.assertEqual(net.model.scale.dtype, torch.float64)
        info = plan(self.crystal, net)
        self.assertEqual(info["engine"], "graph")
        self.assertEqual(info["central_rows"], 9)
        self.assertGreater(info["graph_nodes"], info["energy_roots"])
        with torch.no_grad():
            fc = calculate(self.crystal, net)
        self.assertLess(validate(fc, net)["max_abs"]["image_blocks_eV_A2"], 1e-11)
        self.assertLess(max(wrap_test(self.crystal.to_ase(), fc, net).values()), 1e-11)
        for batch in (1, 2, 5):
            other = calculate(self.crystal, model=model, row_batch=batch, tile=2)
            np.testing.assert_array_equal(fc.R, other.R)
            np.testing.assert_allclose(fc.B, other.B, rtol=0, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "portable export"):
            convert_model(net, self.path)
        self.assertFalse(self.path.exists())

    def test_consistent_positional_inputs(self):
        model = SiteEnergy()
        self.assertEqual(identify(model), identify(model=model))
        net = load_backend(model)
        self.assertEqual(plan(self.crystal, model), plan(self.crystal, net))
        fc = calculate(self.crystal, model)
        self.assertTrue(validate(fc, model)["passed"])
        state = model.state_dict()
        fc = calculate(self.crystal, state, template=model)
        self.assertTrue(validate(fc, state, template=model)["passed"])
        with self.assertRaisesRegex(ValueError, "model options"):
            calculate(self.crystal, net, tile=2)

    def test_pair_cutoff_empty_and_isolated(self):
        net = SiteEnergy()
        net.mosaic_spec = dict(net.mosaic_spec, pair_cutoffs=[[14, 6, 1.95], [6, 6, 1.8]])
        b = load_backend(model=net)
        for crystal in (
            self.crystal,
            Crystal(np.eye(3) * 7, [[0, 0, 0]], [14], [28]),
            Crystal(
                np.diag([3.9, 12.0, 12.0]),
                [[0, 0, 0], [2.13, 0.02, 0.06], [2.3, 5, 5]],
                [14, 6, 6],
                [28, 12, 12],
            ),
        ):
            with self.subTest(n=len(crystal)):
                self.assertLess(validate(crystal, b)["max_abs"]["image_blocks_eV_A2"], 1e-11)
                fields = calculate(crystal, model=net, engine="fields", tile=2)
                expect = calculate(crystal, b)
                np.testing.assert_array_equal(expect.R, fields.R)
                np.testing.assert_allclose(expect.B, fields.B, atol=1e-12, rtol=0)
                np.testing.assert_allclose(expect.forces, fields.forces, atol=1e-12, rtol=0)
        empty = Crystal(np.eye(3) * 7, [[0, 0, 0]], [6], [12])
        fc = calculate(empty, b)
        np.testing.assert_array_equal(fc.B, np.zeros((1, 3, 3)))
        net.mosaic_spec = dict(net.mosaic_spec, requires_neighbors=True)
        with self.assertRaisesRegex(ValueError, "empty support"):
            plan(empty, model=net)
        net.mosaic_spec["requires_neighbors"] = 1
        with self.assertRaisesRegex(ValueError, "requires_neighbors"):
            load_backend(net)

    def test_one_atom_images_and_self_terms(self):
        c = Crystal([[1.66, 0.22, 0.21], [0, 7, 0], [0, 0, 7]], [[0.3, 0.2, 0.1]], [14], [28])
        fc = calculate(c, model=SiteEnergy())
        self.assertEqual(len(fc.R), 9)
        np.testing.assert_allclose(fc.hessian([0, 0, 0]), 0, atol=1e-12)
        self.assertGreater(np.max(np.abs(fc.hessian([0.13, 0.37, 0.25]))), 1e-3)
        self.assertLess(validate(c, model=SiteEnergy())["max_abs"]["image_blocks_eV_A2"], 1e-11)

    def test_field_projection_and_translated_adjoint(self):
        class Channels(SiteEnergy):
            def __init__(self):
                super().__init__()
                self.register_buffer("weights", torch.linspace(0.01, 0.5, 24))

            def forward(self, numbers, edge_index, vectors):
                i, j = edge_index
                r = torch.exp(-vectors.square().sum(1, keepdim=True) * self.weights)
                zeros = r.new_zeros((len(numbers), len(self.weights)))
                h = torch.sin(zeros.index_add(0, i, r))
                v = torch.tanh(h[j] + 0.2 * h[i]) * r
                return (h + zeros.index_add(0, i, v)).square().sum(1)

            def mosaic_fields(self, tape):
                r = tape.apply(
                    lambda x: torch.exp(-x.square().sum(1, keepdim=True) * self.weights),
                    tape.vectors.rows(),
                )
                total = tape.aggregate(lambda v: v, r.rows())
                h = tape.apply(torch.sin, total.rows())
                v = tape.aggregate(
                    lambda u, z, w: torch.tanh(u + 0.2 * z) * w,
                    tape.neighbors(h),
                    tape.centers(h),
                    r.rows(),
                )
                return tape.apply(
                    lambda u, z: (u + z).square().sum(1, keepdim=True), h.rows(), v.rows()
                )

        model = Channels()
        for tile in (1, 16):
            actual = calculate(self.crystal, model=model, engine="fields", tile=tile)
            self.assertGreater(actual.metadata["projected_fields"], 0)
            self.assertTrue(validate(actual, model=model)["passed"])
            reference = calculate(self.crystal, model=model, engine="graph")
            np.testing.assert_array_equal(actual.R, reference.R)
            np.testing.assert_allclose(actual.B, reference.B, rtol=0, atol=1e-12)

    def test_internal_cutoff(self):
        model = SiteEnergy()
        c = Crystal(np.diag([1.85, 7.0, 7.0]), [[0, 0, 0]], [14], [28])
        model.mosaic_spec = dict(model.mosaic_spec, radial_cutoffs_A=[1.85])
        with self.assertRaisesRegex(ValueError, "internal radial cutoff"):
            plan(c, model=model)
        model.mosaic_spec["radial_cutoffs_A"] = [1.81]
        self.assertAlmostEqual(plan(c, model=model)["cutoff_gap_A_capped"], 0.04)

    def test_local_sums_and_means(self):
        from examples.graph_energy import ScalarEnergy
        from mosaic.graph import save_graph

        for mean in (False, True):
            model = ScalarEnergy(mean)
            path = self.path.with_suffix(f".{mean}")
            info = save_graph(model, path, format="torch-export" if mean else "torchscript")
            eager = load_backend(model=model, row_batch=2)
            portable = load_backend(path, sha256=info["sha256"])
            for crystal in (
                self.crystal,
                Crystal(np.diag([1.9, 7.0, 7.0]), [[0, 0, 0]], [6], [12]),
            ):
                ref = calculate(crystal, model=SiteEnergy())
                for net in (eager, portable):
                    fc = calculate(crystal, net)
                    self.assertTrue(validate(fc, net)["passed"])
                    self.assertAlmostEqual(ref.metadata["energy_eV"], fc.metadata["energy_eV"])
                    np.testing.assert_allclose(fc.forces, ref.forces, rtol=0, atol=1e-12)
                    np.testing.assert_array_equal(fc.R, ref.R)
                    np.testing.assert_allclose(fc.B, ref.B, rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "scalar"):
            other = SiteEnergy()
            other.mosaic_spec = dict(other.mosaic_spec, energy_output="total")
            calculate(self.crystal, model=other)

    def test_script_and_cli(self):
        from mosaic.graph import save_graph

        net = SiteEnergy()
        save_graph(net, self.path)
        with self.assertRaises(FileExistsError):
            save_graph(net, self.path)
        info = _cli("identify", self.path)
        self.assertEqual(info["format"], "torchscript")
        self.assertEqual(info["backend"], "graph")
        with self.assertRaisesRegex(ValueError, "execute code"):
            load_backend(self.path)
        b = load_backend(self.path, sha256=info["sha256"])
        archive = calculate(self.crystal, net_to_backend := load_backend(model=net))
        np.testing.assert_allclose(calculate(self.crystal, b).B, archive.B, rtol=0, atol=1e-13)
        self.assertEqual(archive.metadata["sha256"], net_to_backend.sha256)
        atoms = self.path.with_suffix(".xyz")
        self.crystal.to_ase().write(atoms, format="extxyz")
        opts = ["--checkpoint", self.path, "--sha256", info["sha256"]]
        self.assertEqual(_cli("describe", *opts)["model"], "Two-hop example")
        self.assertEqual(_cli("plan", atoms, *opts)["engine"], "graph")
        target = atoms.with_suffix(".npz")
        report = _cli("validate", atoms, *opts, "--save", target)
        self.assertTrue(report["passed"])
        self.assertTrue(_cli("validate", target, *opts)["passed"])
        with patch.dict(os.environ, MOSAIC_CHECKPOINT=str(self.path)):
            self.assertEqual(_cli("describe", "--trust-checkpoint")["backend"], "mosaic.graph")

    def test_embedded_and_explicit_spec(self):
        model = SiteEnergy()
        torch.save(model, self.path)
        self.assertEqual(identify(self.path)["format"], "torch-module")
        with self.assertRaisesRegex(ValueError, "execute code"):
            load_backend(self.path)
        b = load_backend(self.path, trust_checkpoint=True)
        self.assertEqual(b.name, "graph")
        self.assertEqual(b.describe()["sha256_kind"], "file")
        model.mosaic_spec = dict(model.mosaic_spec)
        torch.save(torch.nn.DataParallel(model), self.path)
        b = load_backend(self.path, trust_checkpoint=True)
        self.assertEqual(b.describe()["conversion"]["module_wrapper"], "DataParallel")
        self.assertTrue(validate(self.crystal, b)["passed"])
        torch.jit.save(torch.jit.script(model), str(self.path))
        self.assertIsNone(identify(self.path)["backend"])
        b = load_backend(self.path, trust_checkpoint=True, spec=model.mosaic_spec)
        self.assertTrue(validate(self.crystal, b)["passed"])

    def test_dynamic_torch_export(self):
        from mosaic.graph import save_graph

        model = SiteEnergy()
        result = save_graph(model, self.path, format="torch-export")
        self.assertEqual(identify(self.path)["format"], "torch-export")
        self.assertEqual(max(result["max_abs"].values()), 0)
        net = load_backend(self.path, sha256=result["sha256"])
        for crystal in (self.crystal, Crystal(np.eye(3) * 7, [[0, 0, 0]], [6], [12])):
            fc = calculate(crystal, net)
            np.testing.assert_allclose(fc.B, calculate(crystal, model=model).B, atol=1e-13, rtol=0)
            self.assertTrue(validate(fc, net)["passed"])

    def test_validation_rejects_bad_contract(self):
        model = SiteEnergy()
        for change in (
            {"layers": True},
            {"energy_unit": "hartree"},
            {"length_unit": "nm"},
            {"energy_output": "unknown"},
            {"energy_key": ""},
            {"cutoff_A": float("inf")},
            {"radial_cutoffs_A": [2.8]},
            {"radial_cutoffs_A": [False]},
            {"atomic_numbers": [0]},
            {"atomic_numbers": [14, 14]},
            {"max_neighbors": -1},
            {"receiver_steps": 1},
            {"receiver_steps": True},
            {"pair_cutoffs": [[6, 6, 1.8], [6, 6, 1.9]]},
            {"pair_cutoffs": [[2, 14, 2]]},
        ):
            model.mosaic_spec = dict(SiteEnergy.mosaic_spec, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_backend(model=model)
        model.mosaic_spec = dict(SiteEnergy.mosaic_spec, max_neighbors=1)
        with self.assertRaisesRegex(ValueError, "truncate"):
            calculate(self.crystal, model=model)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            load_backend(model=model, spec=SiteEnergy.mosaic_spec)
        with self.assertRaisesRegex(ValueError, "graph engine"):
            load_backend(model=model, engine="grouped")
        with self.assertRaisesRegex(ValueError, "unsupported element"):
            calculate(Crystal(np.eye(3) * 5, [[0, 0, 0]], [1], [1]), model=model)

    def test_output_validation(self):
        class Invalid(SiteEnergy):
            def forward(self, z, edge, v):
                e = super().forward(z, edge, v)
                return {
                    "sum": e.sum(),
                    "float": e.float(),
                    "nan": e * float("nan"),
                    "detach": e.detach(),
                    "disconnected": e.detach().requires_grad_(),
                }[self.kind]

        for kind in ("sum", "float", "nan", "detach", "disconnected"):
            model = Invalid()
            model.kind = kind
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                calculate(self.crystal, model=model)

    def test_understated_receptive_field(self):
        model = SiteEnergy()
        model.mosaic_spec = dict(model.mosaic_spec, layers=1)
        with self.assertRaisesRegex(ValueError, "declared neighborhood"):
            calculate(self.crystal, model=model, engine="fields")
        with self.assertRaisesRegex(ValueError, "reciprocity|validation failed"):
            validate(self.crystal, model=model, engine="graph")


@unittest.skipUnless(TORCH, "requires PyTorch")
class Transfer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "training"

    def test_nested_and_partial(self):
        value = torch.tensor(0.987654321012345, dtype=torch.double)
        template = SiteEnergy().float()
        state = {"module._orig_mod.model.scale": value}
        torch.save({"state_dict": state, "epoch": 4}, self.path)
        b = load_backend(self.path, template=template, trust_checkpoint=True)
        self.assertEqual(b.model.scale.item(), value.item())
        self.assertEqual(template.scale.dtype, torch.float32)
        self.assertNotEqual(template.scale.item(), value.item())
        self.assertEqual(b.describe()["conversion"]["removed_prefix"], "module._orig_mod.model.")
        for state in (
            {"other": value},
            {"scale": value.reshape(1)},
            {"scale": value.long()},
            {"scale": value * float("nan")},
            {"scale": value, "bias": value},
            {"state_dict": {"scale": value}, "model_state_dict": {"scale": value}},
        ):
            torch.save(state, self.path)
            with self.subTest(keys=list(state)), self.assertRaises(ValueError):
                load_backend(self.path, template=template, trust_checkpoint=True)

    def test_in_memory_state_dict(self):
        src = SiteEnergy()
        state = src.state_dict()
        self.assertEqual(identify(state)["format"], "memory-state")
        actual = load_backend(state, template=SiteEnergy().float())
        self.assertEqual(actual.sha256, load_backend(model=src).sha256)
        self.assertEqual(actual.describe()["sha256_kind"], "state_dict")
        state["scale"].fill_(2.5)
        self.assertEqual(actual.model.scale.item(), 0.7)
        with self.assertRaisesRegex(ValueError, "only to files"):
            load_backend(checkpoint=state, template=src, trust_checkpoint=True)
        for key in ("state_dict", "model_state_dict", "model", "weights"):
            wrapped = {key: state, "optimizer": {"state": object()}}
            self.assertEqual(identify(wrapped)["format"], "memory-checkpoint")
            b = load_backend(checkpoint=wrapped, template=src)
            self.assertEqual(b.model.scale.item(), 2.5)
            self.assertEqual(b.describe()["conversion"]["weights_key"], key)
            self.assertEqual(b.sha256, load_backend(state, template=src).sha256)
        with self.assertRaisesRegex(ValueError, "expected one"):
            load_backend(checkpoint={"state_dict": state, "weights": state}, template=src)
        with self.assertRaisesRegex(ValueError, "template"):
            load_backend({"state_dict": state, "config": {"x": 1}}, template=src)
        with self.assertRaisesRegex(ValueError, "expected one"):
            load_backend({"epoch": 1}, template=src)

    def test_tied_weights(self):
        class Tied(SiteEnergy):
            def __init__(self):
                super().__init__()
                self.tied = self.scale

        model = Tied()
        torch.save({"scale": torch.tensor(0.7), "tied": torch.tensor(0.71)}, self.path)
        with self.assertRaisesRegex(ValueError, "preserve"):
            load_backend(self.path, template=model, trust_checkpoint=True)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires safetensors")
    def test_safetensors(self):
        from safetensors.torch import save_file

        model = SiteEnergy()
        save_file({"scale": torch.tensor(0.5)}, self.path)
        self.assertEqual(identify(self.path)["format"], "safetensors")
        with self.assertRaisesRegex(ValueError, "execute code"):
            load_backend(self.path, template=model)
        b = load_backend(self.path, template=model, sha256=identify(self.path)["sha256"])
        self.assertEqual(b.model.scale.item(), 0.5)
