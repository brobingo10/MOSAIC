"""Native integration checks for extra architecture and checkpoint families."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np

from mosaic import Crystal, calculate, convert_model, identify, load_backend, validate


def installed(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


def example():
    return Crystal(
        [[3.75, 0.25, 0.05], [0.12, 8.0, 0.15], [0.1, -0.12, 8.0]],
        [[0.0, 0.0, 0.0], [1.5, 0.12, 0.04], [1.71, 1.81, -0.1]],
        [6, 14, 6],
        [12, 28, 12],
    )


class Native(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "renamed"
        self.crystal = example()

    def same(self, fc, other):
        np.testing.assert_array_equal(fc.R, other.R)
        np.testing.assert_allclose(fc.B, other.B, atol=2e-11, rtol=0)
        np.testing.assert_allclose(fc.forces, other.forces, atol=2e-11, rtol=0)
        self.assertAlmostEqual(fc.metadata["energy_eV"], other.metadata["energy_eV"], places=10)

    def portable(self, net, fc):
        path = self.path.with_name("portable")
        data = convert_model(net, path, check=self.crystal)
        self.assertLess(max(data["max_abs"].values()), 2e-11)
        self.assertLess(max(data["ifc_max_abs"].values()), 2e-11)
        self.same(fc, calculate(self.crystal, path, sha256=data["sha256"]))
        with self.assertRaises(FileExistsError):
            convert_model(net, path)


@unittest.skipUnless(
    installed("prophet", "e3nn", "torch_geometric", "ase", "matscipy"),
    "requires prophet extra",
)
class MultipleRadii(Native):
    def test_header_transfer_and_empty_inner_shell(self):
        import io

        import torch
        from prophet.model import Prophet

        params = {
            "model_name": "prophet-06",
            "hidden_irreps": "8x0e + 4x1o + 2x2e",
            "cutoffs": [1.65, 2.65],
            "lmax": 2,
            "n_layers": 2,
            "radial_basis_size": 8,
            "radial_mlp_size": 8,
            "radial_mlp_layers": 2,
            "radial_polynomial_p": 6.0,
            "mlp_init_scale": 1.3,
            "index_weights": False,
            "layer_norm": True,
            "shift": 0.2,
            "scale": 1.1,
            "avg_n_neighbors": 3.0,
        }
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(968)
            model = Prophet(n_species=2, atom_energies=[0.1, 0.3], **params)
        config = dict(params, atomic_numbers=[6, 14], atom_energies={"6": 0.1, "14": 0.3})
        state = {k: v for k, v in model.state_dict().items() if ".tp." not in k}
        buf = io.BytesIO()
        torch.save(state, buf)
        self.path.write_bytes(json.dumps(config).encode() + b"\n" + buf.getvalue())
        self.assertEqual(identify(self.path)["format"], "prophet-training")
        self.assertEqual(identify(state)["backend"], "prophet")
        net = load_backend(self.path, trust_checkpoint=True)
        self.assertEqual(net.depth, 3)
        self.assertGreater(net.describe()["conversion"]["generated_angular_buffers"], 0)
        expected = calculate(self.crystal, net)
        self.assertTrue(validate(expected, net)["passed"])
        self.same(
            expected, calculate(self.crystal, checkpoint=state, config=config, engine="grouped")
        )
        self.portable(net, expected)
        with self.assertRaisesRegex(ValueError, "atomic_numbers"):
            load_backend(model)
        model.atomic_numbers = [6, 14]
        self.same(expected, calculate(self.crystal, model=model))
        del state["node_z_emb_fn1.weight"]
        with self.assertRaisesRegex(ValueError, "incompatible state"):
            load_backend("prophet", state, config=config)
        isolated = Crystal(np.diag([2.2, 8.0, 8.0]), [[0, 0, 0]], [14], [28])
        self.assertTrue(validate(isolated, net)["passed"])


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_TACE") == "1" and os.getenv("TECE_CHECKPOINT"),
    "opt in to native TECE checks",
)
class Attention(Native):
    def test_tece(self):
        from tests._models import copper_chain

        b = load_backend(checkpoint=os.environ["TECE_CHECKPOINT"])
        self.assertEqual(b.name, "tece")
        self.assertEqual(identify(model=b.model)["backend"], b.name)
        crystal = Crystal.from_ase(copper_chain())
        self.assertEqual(b.plan(crystal)["engine"], "grouped")
        empty = Crystal(np.eye(3) * (b.cutoff + 1), [[0, 0, 0]], [14], [28])
        with self.assertRaisesRegex(ValueError, "empty support"):
            b.plan(empty)
        chain = calculate(crystal, b)
        self.assertGreater(len(chain.R), 1)
        self.assertLess(chain.asr, 1e-10)
        self.assertLess(chain.reciprocity, 1e-10)
        # A full native Hessian on the repeated chain is memory intensive.
        # The isolated pair checks all 36 Cartesian entries in a single cell.
        dimer = Crystal(np.eye(3) * 16, [[0, 0, 0], [2.375, 0.25, 0.125]], [29, 29], [63.55, 63.55])
        result = validate(dimer, b, method="direct")
        self.assertLess(result["max_abs"]["image_blocks_eV_A2"], 2e-11)


@unittest.skipUnless(installed("mace", "e3nn", "ase", "matscipy"), "requires MACE extra")
class PolynomialProducts(Native):
    def test_layout_and_dispatch(self):
        from tests._compare import check
        from tests._models import architecture

        for index in (0, 5, 24, 25):
            with self.subTest(index=index):
                model, head = architecture(index)
                options = {"model": model, "head": head, "tile": 7}
                backend = load_backend(**options)
                fc = calculate(self.crystal, backend)
                self.assertEqual(fc.metadata["engine"], "product")
                ref = calculate(self.crystal, engine="grouped", row_batch=4, **options)
                self.assertLess(check(ref, fc, extended=True)["errors"]["ifc"], 1e-10)
                self.assertTrue(validate(fc, backend)["passed"])
        net, head = architecture(1)
        backend = load_backend(net, head=head)
        self.assertEqual(backend.plan(self.crystal)["engine"], "product")
        hook = backend.model.register_forward_hook(lambda *_: None)
        with hook:
            self.assertIn("instrumented", backend.plan(self.crystal)["mace_fallback"])
        self.assertEqual(backend.plan(self.crystal)["engine"], "product")
        with self.assertRaisesRegex(ValueError, "head"):
            load_backend(net)

    def test_config_and_native_script(self):
        from copy import deepcopy

        import torch
        from e3nn.util.jit import compile as compile_e3nn
        from mace.tools.scripts_utils import convert_to_json_format, extract_config_mace_model

        from mosaic._portable import script_functions
        from tests._models import architecture

        model, head = architecture(1)
        net = load_backend(model, head=head)
        self.assertEqual(identify(model=model)["metadata"]["heads"], list(model.heads))
        torch.save(model, self.path)
        self.assertEqual(identify(self.path)["metadata"]["heads"], list(model.heads))
        with self.assertRaisesRegex(ValueError, "choose exactly one MACE head") as error:
            load_backend(self.path, trust_checkpoint=True)
        self.assertEqual(error.exception.heads, list(model.heads))
        expected = calculate(self.crystal, net)
        config = convert_to_json_format(extract_config_mace_model(net.model))
        params = {"module." + k: v for k, v in model.state_dict().items()}
        torch.save({"state_dict": params, "config": config}, self.path)
        self.assertEqual(identify(self.path)["metadata"]["heads"], list(model.heads))
        restored = load_backend(self.path, trust_checkpoint=True, head=head)
        self.assertEqual(restored.describe()["conversion"]["removed_prefix"], "module.")
        self.same(expected, calculate(self.crystal, restored))
        with script_functions():
            script = torch.jit.script(compile_e3nn(deepcopy(net.model)))
        for name in ("config.json", "architecture"):
            with self.subTest(metadata=name):
                torch.jit.save(script, str(self.path), _extra_files={name: json.dumps(config)})
                self.assertEqual(identify(self.path)["format"], "mace-torchscript")
                self.assertEqual(identify(self.path)["metadata"]["heads"], list(model.heads))
                restored = load_backend(self.path, trust_checkpoint=True, head=head)
                conversion = restored.describe()["conversion"]
                self.assertEqual(conversion["script_config"], name)
                self.assertNotIn("neighbor_attributes", conversion)
                self.same(expected, calculate(self.crystal, restored))
        self.assertTrue(validate(self.crystal, restored)["passed"])
        self.portable(net, expected)

    def test_legacy_mace_script(self):
        import torch
        from mace.tools.scripts_utils import convert_to_json_format, extract_config_mace_model

        from tests._models import architecture

        model, head = architecture(1)
        for i, layer in enumerate(model.interactions):
            layer.avg_num_neighbors.fill_(3.25 + i / 7)
        config = convert_to_json_format(extract_config_mace_model(model))
        # Recreate the old serialized layout without requiring an older MACE install.
        # The export's attributes live outside state_dict, unlike today's buffers.
        legacy = torch.nn.Module()
        legacy.heads = list(model.heads)
        for name, tensor in model.state_dict().items():
            *parents, key = name.split(".")
            branch = legacy
            for part in parents:
                if not hasattr(branch, part):
                    branch.add_module(part, torch.nn.Module())
                branch = getattr(branch, part)
            if key == "avg_num_neighbors":
                branch.avg_num_neighbors = tensor.item()
            else:
                branch.register_buffer(key, tensor)

        def export():
            torch.jit.save(
                torch.jit.script(legacy),
                str(self.path),
                _extra_files={"config.yaml": json.dumps(config)},
            )

        config["heads"] = str(legacy.heads)
        export()
        restored = load_backend(self.path, trust_checkpoint=True, head=head)
        conversion = restored.describe()["conversion"]
        self.assertEqual(conversion["script_config"], "config.yaml")
        self.assertEqual(len(conversion["neighbor_attributes"]), len(model.interactions))
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(restored.model.state_dict()[key], tensor), key)
        self.same(
            calculate(self.crystal, model=model, head=head),
            calculate(self.crystal, restored),
        )

        config["heads"] = legacy.heads[::-1]
        export()
        with self.assertRaisesRegex(ValueError, "head order"):
            load_backend(self.path, trust_checkpoint=True, head=head)
        config["heads"] = legacy.heads
        first = getattr(legacy.interactions, "0")
        first.avg_num_neighbors = float("nan")
        export()
        with self.assertRaisesRegex(ValueError, "normalization"):
            load_backend(self.path, trust_checkpoint=True, head=head)
        del first.avg_num_neighbors
        export()
        with self.assertRaisesRegex(ValueError, "normalization"):
            load_backend(self.path, trust_checkpoint=True, head=head)


@unittest.skipUnless(installed("torch_geometric", "ase", "matscipy"), "requires SchNet extra")
class ContinuousFilters(Native):
    config: ClassVar[dict] = {
        "hidden_channels": 12,
        "num_filters": 10,
        "num_interactions": 3,
        "num_gaussians": 8,
        "cutoff": 2.65,
        "mean": 0.2,
        "std": 0.9,
    }

    def setUp(self):
        super().setUp()
        import torch
        from torch_geometric.nn.models import SchNet

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(87)
            self.model = SchNet(**self.config, atomref=torch.randn(100, 1))
            self.model.scale = 1.2

    def test_schnet_round_trips(self):
        import torch

        self.assertEqual(identify(model=self.model)["backend"], "schnet")
        expected = calculate(self.crystal, model=self.model)
        self.assertTrue(validate(expected, model=self.model)["passed"])
        for mode in ("graph", "projected", "grouped", "edge", "fields"):
            self.same(expected, calculate(self.crystal, model=self.model, engine=mode, row_batch=2))

        config = dict(self.config, scale=1.2)
        for model in (self.model, self.model.double()):
            weights = {"module." + k: v for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": weights, "model_config": config}, self.path)
            self.assertEqual(identify(self.path)["backend"], "schnet")
            self.assertEqual(identify(weights)["backend"], "schnet")
            wrapped = {"model_state_dict": weights, "model_config": config}
            self.assertEqual(identify(wrapped)["backend"], "schnet")
            self.same(expected, calculate(self.crystal, checkpoint=wrapped))
            with self.assertRaisesRegex(ValueError, "multiple architecture"):
                load_backend(wrapped, config=config)
            self.same(expected, calculate(self.crystal, checkpoint=weights, config=config))
            b = load_backend(self.path, trust_checkpoint=True)
            self.assertEqual(b.describe()["conversion"]["removed_prefix"], "module.")
            self.same(expected, calculate(self.crystal, b))
        self.portable(b, expected)
        lightning = {
            "pytorch-lightning_version": "2.4.0",
            "hyper_parameters": {"learning_rate": 1e-3, "model_kwargs": config},
            "state_dict": weights,
        }
        torch.save(lightning, self.path)
        self.assertEqual(identify(self.path)["format"], "lightning")
        self.assertEqual(identify(lightning)["architecture"], "embedded")
        fitted = load_backend(self.path, trust_checkpoint=True)
        self.assertEqual(fitted.describe()["conversion"]["trainer_config"], "model_kwargs")
        self.same(expected, calculate(self.crystal, fitted))
        del lightning["hyper_parameters"]["model_kwargs"]
        torch.save(lightning, self.path)
        self.assertEqual(identify(self.path)["architecture"], "required")
        self.same(
            expected, calculate(self.crystal, self.path, config=config, trust_checkpoint=True)
        )
        torch.save(weights, self.path)
        self.same(
            expected, calculate(self.crystal, self.path, config=config, trust_checkpoint=True)
        )
        self.same(
            expected, calculate(self.crystal, self.path, template=model, trust_checkpoint=True)
        )
        with self.assertRaisesRegex(ValueError, "template"):
            load_backend(self.path, trust_checkpoint=True)
        with self.assertRaisesRegex(ValueError, "offsets"):
            load_backend(self.path, trust_checkpoint=True, config=dict(config, cutoff=5.0))

    def _shards(self, *, safe):
        import torch

        root = self.path
        root.mkdir()
        config = root / "config.json"
        config.write_text(json.dumps(dict(self.config, scale=1.2)))
        state = {"module." + key: v.clone() for key, v in self.model.state_dict().items()}
        index = root / (("model.safetensors" if safe else "pytorch_model.bin") + ".index.json")
        assignment = {key: f"shard-{i % 3}" for i, key in enumerate(state)}
        for filename in set(assignment.values()):
            tensors = {k: state[k] for k, f in assignment.items() if f == filename}
            if safe:
                from safetensors.torch import save_file

                save_file(tensors, root / filename)
            else:
                torch.save(tensors, root / filename)
        index.write_text(json.dumps({"weight_map": assignment}))
        info = identify(index)
        self.assertEqual(info["backend"], "schnet")
        self.assertEqual(info["format"], "safetensors-index" if safe else "torch-index")
        backend = load_backend(str(root), sha256=info["sha256"])
        fc = calculate(self.crystal, backend)
        self.assertEqual(fc.metadata["sha256_kind"], "bundle")
        self.assertEqual(len(fc.metadata["weight_files"]), 3)
        self.same(calculate(self.crystal, self.model), fc)
        self.assertTrue(validate(fc, index, sha256=info["sha256"])["passed"])
        with self.assertRaisesRegex(ValueError, "multiple"):
            load_backend(root, config=self.config, sha256=info["sha256"])
        del assignment[next(iter(assignment))]
        index.write_text(json.dumps({"weight_map": assignment}))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_backend(index, sha256=info["sha256"])
        with self.assertRaisesRegex(ValueError, "weight_map"):
            load_backend(index, trust_checkpoint=True)

    def test_torch_shards(self):
        self._shards(safe=False)

    @unittest.skipUnless(installed("safetensors"), "requires safetensors")
    def test_safetensors_shards(self):
        self._shards(safe=True)

    def test_unsharded_directory(self):
        import torch

        self.path.mkdir()
        torch.save(self.model.state_dict(), self.path / "pytorch_model.bin")
        record = {
            "format": "mosaic.weights/1",
            "backend": "schnet",
            "config": dict(self.config, scale=1.2),
        }
        (self.path / "config.json").write_text(json.dumps(record))
        self.assertEqual(identify(self.path)["format"], "torch-directory")
        b = load_backend(self.path, trust_checkpoint=True)
        self.same(calculate(self.crystal, self.model), calculate(self.crystal, b))

    def test_schnet_rejects_ambiguous_energy(self):
        from torch_geometric.nn.models import SchNet

        for model in (SchNet(**self.config, readout="mean"), SchNet(**self.config, dipole=True)):
            with self.assertRaisesRegex(ValueError, "additive"):
                load_backend(model=model)
        model = SchNet(**self.config, max_num_neighbors=1)
        with self.assertRaisesRegex(ValueError, "truncate"):
            calculate(self.crystal, model=model)

    @unittest.skipUnless(installed("safetensors"), "requires safetensors")
    def test_safetensors_architecture(self):
        from safetensors.torch import save_file

        config = dict(self.config, scale=1.2)
        manifest = {"format": "mosaic.weights/1", "backend": "schnet", "config": config}
        # PyG registers the filter MLP at two paths. Preserve every name.
        weights = {key: value.clone() for key, value in self.model.state_dict().items()}
        save_file(weights, self.path, metadata={"mosaic": json.dumps(manifest)})
        info = identify(self.path)
        self.assertEqual(info["format"], "safetensors")
        self.assertEqual(info["backend"], "schnet")
        b = load_backend(self.path, sha256=info["sha256"])
        self.same(calculate(self.crystal, model=self.model), calculate(self.crystal, b))
        with self.assertRaisesRegex(ValueError, "multiple"):
            load_backend(self.path, config=config, sha256=info["sha256"])


@unittest.skipUnless(installed("nequip", "allegro"), "requires Allegro extra")
class EdgeFeatures(Native):
    def test_allegro(self):
        from allegro.model import AllegroModel
        from nequip.utils.global_state import global_state_initialized, set_global_state

        if not global_state_initialized():
            set_global_state()
        net = AllegroModel(
            seed=42,
            model_dtype="float64",
            r_max=2.65,
            type_names=["C", "Si"],
            avg_num_neighbors=3.0,
            num_layers=2,
            l_max=2,
            num_scalar_features=8,
            num_tensor_features=4,
            do_derivatives=False,
            radial_chemical_embed={
                "_target_": "allegro.nn.TwoBodyBesselScalarEmbed",
                "num_bessels": 4,
            },
        )
        b = load_backend(model=net)
        self.assertEqual(b.depth, 1)
        self.assertIn("Allegro", b.describe()["model"])
        fc = calculate(self.crystal, b)
        self.assertTrue(validate(fc, b)["passed"])
        for engine in ("graph", "projected", "grouped"):
            self.same(fc, calculate(self.crystal, model=net, engine=engine, row_batch=2))
        self.portable(b, fc)

    def test_resolved_state(self):
        import torch
        from allegro.model import AllegroModel
        from nequip.model import NequIPGNNModel
        from nequip.utils.global_state import global_state_initialized, set_global_state

        if not global_state_initialized():
            set_global_state()
        common = {
            "seed": 48,
            "model_dtype": "float64",
            "r_max": 2.65,
            "type_names": ["C", "Si"],
            "avg_num_neighbors": 3.0,
            "num_layers": 2,
            "l_max": 1,
            "do_derivatives": False,
        }
        for cls, name, kw in (
            (
                NequIPGNNModel,
                "nequip.model.NequIPGNNModel",
                {"num_features": 5, "radial_mlp_width": 8},
            ),
            (
                AllegroModel,
                "allegro.model.AllegroModel",
                {
                    "radial_chemical_embed": {
                        "_target_": "allegro.nn.TwoBodyBesselScalarEmbed",
                        "num_bessels": 4,
                    },
                    "num_scalar_features": 8,
                    "num_tensor_features": 4,
                },
            ),
        ):
            with self.subTest(model=name):
                model = cls(**common, **kw)
                config = dict(_target_=name, **common, **kw)
                torch.save({"config": config, "state_dict": model.state_dict()}, self.path)
                self.assertEqual(identify(self.path)["backend"], "nequip")
                restored = load_backend(self.path, trust_checkpoint=True)
                self.same(calculate(self.crystal, model=model), calculate(self.crystal, restored))


@unittest.skipUnless(installed("chgnet"), "requires CHGNet extra")
class JointFeatures(Native):
    def test_atom_bond_angle(self):
        import torch
        from chgnet.model.model import CHGNet

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(3)
            model = CHGNet(
                atom_fea_dim=8,
                bond_fea_dim=8,
                angle_fea_dim=8,
                n_conv=3,
                atom_graph_cutoff=2.65,
                bond_graph_cutoff=2.2,
                composition_model=None,
                is_intensive=False,
            )
        b = load_backend(model=model)
        fc = calculate(self.crystal, b)
        self.assertEqual(fc.metadata["engine"], "graph")
        self.assertTrue(validate(fc, b)["passed"])
        torch.save({"model": model.as_dict(), "epoch": 3}, self.path)
        self.assertEqual(identify(self.path)["backend"], "chgnet")
        memory = {"model": model.as_dict(), "epoch": 3}
        self.assertEqual(identify(memory)["backend"], "chgnet")
        self.same(fc, calculate(self.crystal, checkpoint=memory))
        self.same(fc, calculate(self.crystal, self.path, trust_checkpoint=True))
        self.same(fc, calculate(self.crystal, model=model, row_batch=2))
        self.same(fc, calculate(self.crystal, model=model, engine="fields", tile=2))
        self.portable(b, fc)

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_CHGNET") == "1", "opt in to pretrained CHGNet")
    def test_pretrained(self):
        from tests._models import copper_chain

        b = load_backend(checkpoint=os.environ["CHGNET_CHECKPOINT"])
        self.assertEqual(b.name, "chgnet")
        for atoms in (Path(__file__).resolve().parents[1] / "examples/la.extxyz", copper_chain()):
            self.assertTrue(validate(atoms, b)["passed"])


@unittest.skipUnless(installed("mattersim"), "requires MatterSim extra")
class DirectedBonds(Native):
    def test_m3gnet(self):
        import torch
        from mattersim.forcefield.m3gnet.m3gnet import M3Gnet

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(134)
            net = M3Gnet(
                num_blocks=2,
                units=12,
                max_l=3,
                max_n=3,
                cutoff=2.65,
                threebody_cutoff=2.3,
                device="cpu",
            )
        torch.save({"model": net.state_dict(), "model_args": net.model_args}, self.path)
        self.assertEqual(identify(model=net)["backend"], "mattersim")
        self.assertEqual(identify(self.path)["format"], "mattersim-training")
        b = load_backend(self.path, trust_checkpoint=True)
        expected = calculate(self.crystal, b)
        self.assertTrue(validate(expected, b)["passed"])
        memory = {"model": net.state_dict(), "model_args": net.model_args}
        self.same(expected, calculate(self.crystal, checkpoint=memory))
        actual = calculate(self.crystal, model=net, engine="fields", tile=2)
        self.same(expected, actual)
        self.portable(b, expected)

    @unittest.skipUnless(
        os.getenv("MOSAIC_TEST_MATTERSIM") == "1", "opt in to pretrained MatterSim"
    )
    def test_pretrained(self):
        from tests._models import copper_chain

        b = load_backend(checkpoint=os.environ["MATTERSIM_CHECKPOINT"])
        self.assertEqual(b.name, "mattersim")
        self.assertTrue(validate(copper_chain(), b)["passed"])
