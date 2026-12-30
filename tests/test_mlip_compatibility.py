"""Content probes, trust boundaries and exact restoration of older user fits."""

import hashlib
import importlib.util
import io
import json
import os
import pickle
import sys
import tempfile
import unittest
from collections import OrderedDict
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from mosaic import identify, load_backend, models
from mosaic.cli import main

LEGACY = (
    "radial_basis.basis.bessel_weights",
    "chemical_embedding.linear.weight",
    "layer0_convnet.conv.linear_1.weight",
    "output_hidden_to_scalar.linear.weight",
)
MACE = ("node_embedding.linear.weight", "products.0.symmetric_contractions.contractions.0.weights")
CHGNET = ("atom_conv_layers.0.weight", "bond_basis_expansion.weight")


class _Marker:
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return os.mkdir, (self.path,)


class _Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "other-family.txt"
        self.marker = self.root / "ran"

    def archive(self, entries, prefix="renamed/"):
        with ZipFile(self.path, "w") as archive:
            for key, value in entries.items():
                archive.writestr(prefix + key, value)

    def cli(self, *args, error=None):
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
            argv = [*map(str, args), "--json"]
            if error:
                with self.assertRaises(SystemExit) as status:
                    main(argv)
                self.assertEqual(status.exception.code, 2)
            else:
                main(argv)
        data = json.loads(output.getvalue())
        if error:
            self.assertEqual(data["error"]["code"], error, data)
            return data["error"]["message"]
        return data["result"]

    def check_interfaces(self, family, fmt, architecture):
        info = identify(self.path)
        self.assertEqual((info["backend"], info["format"]), (family, fmt))
        self.assertEqual(info["architecture"], architecture)
        if info.get("sha256_kind") != "bundle":
            self.assertEqual(info["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        with redirect_stdout(io.StringIO()) as output:
            main(["identify", str(self.path)])
        self.assertEqual(json.loads(output.getvalue()), info)
        (entry,) = models.discover(self.root)
        for key in ("format", "sha256", "architecture", "reason"):
            self.assertEqual(getattr(entry, key), info.get(key))
        self.assertEqual(entry.family, family)
        self.assertEqual(entry.metadata, info.get("metadata", {}))
        result = self.cli("models", "info", entry.model_id, "--model-dir", self.root)
        self.assertEqual(result["entry"], json.loads(json.dumps(entry.as_dict())))
        return entry


class Probes(_Fixture):
    def test_live_package_importer_names(self):
        for prefix in ("", "<torch_package_0>.", "<torch_package_127>."):
            module = prefix + "nequip.nn.graph_model"
            graph = type("GraphModel", (), {"__module__": module})()
            self.assertEqual(identify(model=graph)["backend"], "nequip")
        for prefix in ("<unrelated_0>.", "<torch_package_example>.", "text "):
            module = prefix + "nequip.nn.graph_model"
            graph = type("GraphModel", (), {"__module__": module})()
            self.assertIsNone(identify(model=graph)["backend"])

    def test_legacy_extras_are_data_only(self):
        original = "torch" in sys.modules
        script = {
            "constants.pkl": b"",
            "data.pkl": pickle.dumps(_Marker(self.marker)),
            "extra/r_max": "5.0",
            "extra/type_names": "H C N O S",
            "extra/n_species": "5",
            "extra/nequip_version": "0.5.6",
        }
        for version in ("0.5.6", "0.6.1"):
            script["extra/nequip_version"] = version
            if version == "0.6.1":
                script["extra/model_dtype"] = "float32"
            self.archive(script)
            entry = self.check_interfaces("nequip", "nequip-legacy-torchscript", "embedded")
            self.assertEqual(entry.metadata["type_names"], ["H", "C", "N", "O", "S"])
            self.assertEqual(entry.metadata["nequip_version"], version)
            self.assertEqual(entry.metadata["r_max"], 5)
            with self.assertRaisesRegex(ValueError, "execute code"):
                entry.load()
        self.assertFalse(self.marker.exists())
        self.assertEqual(original, "torch" in sys.modules)

    def test_script_evidence_and_conflicts(self):
        script = {"constants.pkl": b"", "extra/r_max": "4", "extra/type_names": "C O"}
        self.archive(script)
        self.assertIsNone(identify(self.path)["backend"])
        script["code/__torch__/nequip/nn/_graph_mixin.py"] = b""
        self.archive(script)
        self.assertEqual(identify(self.path)["format"], "nequip-legacy-torchscript")
        script["extra/model_dtype"] = "float64"
        self.archive(script)
        self.assertEqual(identify(self.path)["format"], "nequip-torchscript")
        script["extra/nequip_version"] = "0.5.6"
        for name, value in (
            ("r_max", "nan"),
            ("r_max", "-1"),
            ("n_species", "3"),
            ("type_names", "H H"),
            ("type_names", "C" * 16385),
        ):
            self.archive({**script, "extra/" + name: value})
            with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
                identify(self.path)
        self.archive(
            {
                "x/constants.pkl": b"",
                "y/extra/nequip_version": "0.5.6",
                "y/extra/r_max": "5",
                "y/extra/type_names": "Si",
            },
            prefix="",
        )
        self.assertIsNone(identify(self.path)["backend"])
        self.archive(script)
        with ZipFile(self.path, "a") as archive, self.assertWarns(UserWarning):
            archive.writestr("renamed/extra/r_max", "1")
        with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
            identify(self.path)

    def test_namespaces_and_wrappers(self):
        for protocol in (2, 4, 5):
            for wrapper in ("model", "state_dict", "model_state", "network_state_dict"):
                prefix = "module._orig_mod.model.func."
                state = OrderedDict.fromkeys((prefix + name for name in LEGACY), 1)
                data = {
                    wrapper: state,
                    "notes": "mace.modules.models",
                    "optimizer": {**dict.fromkeys(MACE), "config": {"epochs": 2}},
                }
                self.archive({"data.pkl": pickle.dumps(data, protocol=protocol)})
                info = identify(self.path)
                self.assertEqual(info["backend"], "nequip")
                self.assertEqual(info["format"], "nequip-legacy-state")
                self.assertEqual(info["architecture"], "required")
                self.assertEqual(identify(data)["backend"], "nequip")
        self.path.write_bytes(pickle.dumps(dict.fromkeys([*LEGACY, *MACE])))
        self.assertEqual(identify(self.path)["candidates"], ["mace", "nequip"])
        self.assertIsNone(identify(self.path)["backend"])
        for data in (
            dict.fromkeys(("scale_by", "shift_by", "model._empty")),
            dict.fromkeys([*LEGACY[:-1], "elsewhere." + LEGACY[-1]]),
            dict.fromkeys(("teacher." + MACE[0], "student." + MACE[1])),
            dict.fromkeys(("teacher.edge_norm._rmax_recip", "student.layer0_convnet.conv.weight")),
            {"optimizer": dict.fromkeys(LEGACY), "note": "trained with mace.modules.models"},
            {"comments": list(MACE), "model": {"unrelated.weight": 1}},
        ):
            self.path.write_bytes(pickle.dumps(data))
            self.assertIsNone(identify(self.path)["backend"])
            self.assertIsNone(identify(data)["backend"])

    def test_lightning_trainer_requires_structured_evidence(self):
        data = {
            "pytorch-lightning_version": "2.5",
            "state_dict": {"model.edge_norm._rmax_recip": 1, "model.layer0_convnet.conv.weight": 1},
            "hyper_parameters": {"info_dict": {"training_module": {}, "versions": {}}},
            "hyper_parameters.info_dict.training_module": 1,
        }
        trainer = data["hyper_parameters"]["info_dict"]["training_module"]
        for target, native in (
            ("other.train.LightningModule", False),
            ("nequip.train.lightning.NequIPLightningModule", True),
        ):
            trainer["_target_"] = target
            self.archive({"data.pkl": pickle.dumps(data)})
            info = identify(self.path)
            self.assertEqual(info["format"], "lightning")
            self.assertEqual(info["architecture"], "embedded" if native else "required")
            self.assertEqual(info.get("metadata"), {"training": "nequip"} if native else None)

    def test_weights_diagnostics_and_authorization_order(self):
        for keys, family, fmt, detail in (
            (MACE, "mace", "torch-checkpoint", "layer normalizations"),
            (CHGNET, "chgnet", "torch-state", "model_args"),
            (LEGACY, "nequip", "nequip-legacy-state", "type order"),
        ):
            data = dict.fromkeys(keys, 1)
            if keys == MACE:
                data = {"model": data, "epoch": 44}
            self.archive({"data.pkl": pickle.dumps(data)})
            entry = self.check_interfaces(family, fmt, "required")
            self.assertIn(detail, entry.reason)
            self.assertEqual("--config" in entry.selection_flags, keys != LEGACY)
            with (
                patch("mosaic.backends.import_module") as imported,
                patch("mosaic.cli._as_crystal"),
            ):
                with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
                    entry.load()
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    entry.load(sha256="0" * 64)
                with self.assertRaisesRegex(ValueError, detail):
                    entry.load(sha256=entry.sha256)
                for args in (
                    ("--model", entry.model_id, "--model-dir", self.root),
                    ("--checkpoint", self.path),
                ):
                    message = self.cli(
                        "plan",
                        "atoms.xyz",
                        *args,
                        "--sha256",
                        entry.sha256,
                        error="architecture_required",
                    )
                    self.assertEqual(message, entry.reason)
                imported.assert_not_called()

    def test_npz_requires_model_and_dataset_evidence(self):
        config = {
            "config": {"node_irreps": "4x0e", "num_layers": 3, "l_max": 1, "num_bessel": 8},
            "dataset_info": {"atomic_energies_map": {}, "cutoff_distance_angstrom": 5.0},
        }
        for name, valid in (
            ("tensor.npy", False),
            ("params#mlip_network#NequipBlock_0#NequipLayer_2#kernel.npy", True),
        ):
            inner = io.BytesIO()
            with ZipFile(inner, "w") as z:
                z.writestr(name, pickle.dumps(_Marker(self.marker)))
            for prefix in ("", "wrapper/"):
                self.archive(
                    {"hyperparams.json": json.dumps(config), "params.npz": inner.getvalue()},
                    prefix=prefix,
                )
                if valid:
                    entry = self.check_interfaces("nequip", "nequip-npz", "unsupported")
                    with self.assertRaisesRegex(ValueError, "original runtime"):
                        entry.load(sha256=entry.sha256)
                else:
                    self.assertIsNone(identify(self.path)["backend"])
        for params in ('{"config": 1, "config": 2}', "{}", '{"model":"nequip"}'):
            self.archive({"hyperparams.json": params, "params.npz": inner.getvalue()})
            self.assertIsNone(identify(self.path)["backend"])
        self.assertFalse(self.marker.exists())

    def test_bec_is_not_an_energy_only_checkpoint(self):
        data = {
            "config": {"is_train_bec": True, "num_convolution_layer": 3},
            "model_state_dict": {"predict_bec.linear.weight": 1},
        }
        self.archive({"data.pkl": pickle.dumps(data)})
        entry = self.check_interfaces("sevennet", "sevennet-training", "unsupported")
        with self.assertRaisesRegex(ValueError, "Born effective charge"):
            entry.load(sha256=entry.sha256)
        self.assertEqual(identify(data)["architecture"], "unsupported")

    def test_template_pin_is_separate(self):
        self.archive({"data.pkl": pickle.dumps(dict.fromkeys(LEGACY))})
        template = self.root / "template"
        with ZipFile(template, "w") as archive:
            for k, v in {
                "constants.pkl": "",
                "extra/nequip_version": "0.5.6",
                "extra/type_names": "C O",
                "extra/r_max": "5.0",
            }.items():
                archive.writestr("model/" + k, v)
        args = (
            "plan",
            "cell",
            "--checkpoint",
            self.path,
            "--template",
            template,
            "--sha256",
            identify(self.path)["sha256"],
        )
        with patch("mosaic.cli._as_crystal"), patch("mosaic.backends.import_module") as imported:
            detail = self.cli(*args, error="authorization_required")
            self.assertIn("--template-sha256", detail)
            self.cli(*args, "--template-sha256", "0" * 64, error="digest_mismatch")
            imported.assert_not_called()

    def test_duplicate_or_oversize_configuration(self):
        self.archive({"data.pkl": pickle.dumps(dict.fromkeys(MACE))})
        path = self.root / "constructor"
        for text in ('{"r_max":5,"r_max":4}', " " * (4 << 20) + "{}"):
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, "duplicate|4 MiB"):
                load_backend(self.path, config=path, trust_checkpoint=True)

    def test_legacy_safetensors_and_shards(self):
        header = json.dumps({key: {} for key in LEGACY}).encode()
        self.path.write_bytes(len(header).to_bytes(8, "little") + header)
        entry = self.check_interfaces("nequip", "safetensors", "required")
        self.assertIn("--template", entry.selection_flags)
        self.assertNotIn("--config", entry.selection_flags)
        self.path.unlink()
        table = {}
        for i, key in enumerate(LEGACY):
            header = json.dumps({key: {}}).encode()
            table[key] = f"part-{i}"
            (self.root / table[key]).write_bytes(len(header).to_bytes(8, "little") + header)
        self.path.write_text(json.dumps({"weight_map": table}))
        entry = self.check_interfaces("nequip", "safetensors-index", "required")
        self.assertIn("type order", entry.reason)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class RestrictedWeights(_Fixture):
    @unittest.skipUnless(importlib.util.find_spec("nequip"), "requires NequIP")
    def test_lightning_checks_all_objects_before_native_loader(self):
        import torch

        data = {
            "pytorch-lightning_version": "2.5",
            "state_dict": {"edge_norm._rmax_recip": torch.ones(1), "convnet.weight": torch.ones(1)},
            "hyper_parameters": {
                "info_dict": {
                    "training_module": {"_target_": "nequip.train.lightning.NequIPLightningModule"},
                    "versions": {"nequip": "0.19.2"},
                }
            },
            "payload": _Marker(self.marker),
        }
        torch.save(data, self.path)
        self.assertEqual(identify(self.path)["metadata"]["training"], "nequip")
        with patch("mosaic.nequip._saved") as loader:
            with self.assertRaisesRegex(ValueError, "Restricted loading"):
                load_backend(self.path, trust_checkpoint=True, species_map={"H": "H"})
            loader.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_sevennet_float_metadata_keeps_restricted_loading(self):
        import numpy as np
        import torch

        from mosaic._weights import _read
        from mosaic.checkpoints import _snapshot

        data = {
            "config": {"num_convolution_layer": 3, "shift": np.array([1.25], np.float32)},
            "model_state_dict": {
                "onehot_to_feature_x.weight": torch.ones(1),
                "0_convolution.conv.weight": torch.ones(1),
            },
        }
        with torch.serialization.safe_globals([np.dtype]):
            previous = set(torch.serialization.get_safe_globals())
            for bad in (False, True):
                if bad:
                    data["payload"] = _Marker(self.marker)
                torch.save(data, self.path)
                with (
                    _snapshot(self.path, "auto", sha256=identify(self.path)["sha256"]) as source,
                    patch("torch.load", wraps=torch.load) as loader,
                ):
                    if bad:
                        with self.assertRaises(pickle.UnpicklingError):
                            _read(source)
                    else:
                        self.assertEqual(_read(source)["config"]["shift"].item(), 1.25)
                    loader.assert_called_once_with(
                        source.path, map_location="cpu", weights_only=True
                    )
                self.assertEqual(set(torch.serialization.get_safe_globals()), previous)
        self.assertFalse(self.marker.exists())

    def test_reducer_is_never_retried_unrestricted(self):
        import torch

        from mosaic._weights import _read
        from mosaic.checkpoints import _snapshot

        data = {
            "state_dict": dict.fromkeys(MACE, torch.ones(2)),
            "config": {"epoch": 1},
            "payload": _Marker(self.marker),
            "_modules": {},
            "_parameters": {},
            "_buffers": {},
        }
        torch.save(data, self.path)
        info = identify(self.path)
        self.assertNotEqual(info["format"], "torch-module")
        with (
            _snapshot(self.path, "auto", sha256=info["sha256"]) as source,
            patch("torch.load", wraps=torch.load) as loader,
        ):
            with self.assertRaises(pickle.UnpicklingError):
                _read(source)
            loader.assert_called_once_with(source.path, map_location="cpu", weights_only=True)
        self.assertFalse(self.marker.exists())


@unittest.skipUnless(
    os.getenv("MOSAIC_TEST_LEGACY_NEQUIP") and importlib.util.find_spec("nequip"),
    "requires an independently pinned pre-0.7 NequIP deployment with H and O",
)
class LegacyDeployment(_Fixture):
    def test_direct_template_and_live_model(self):
        import numpy as np
        import torch
        from ase import Atoms

        from mosaic import calculate, validate

        original = Path(os.environ["MOSAIC_TEST_LEGACY_NEQUIP"])
        digest = os.environ["MOSAIC_TEST_LEGACY_NEQUIP_SHA256"]
        net = load_backend(original, sha256=digest)
        self.assertTrue(net.legacy)
        atoms = Atoms(
            "OH2",
            positions=[[0, 0, 0], [0.97, 0.03, 0], [-0.24, 0.93, 0.02]],
            cell=[5.03, 30, 32],
            pbc=True,
        )
        expected = calculate(atoms, net)
        self.assertTrue(validate(expected, net, method="direct")["passed"])
        state = net.model.state_dict()
        torch.save({"model": state}, self.path)
        self.assertEqual(identify(self.path)["format"], "nequip-legacy-state")
        restored = load_backend(self.path, template=net.model, trust_checkpoint=True)
        self.assertEqual(restored.describe()["conversion"]["template_script_sha256"], digest)
        for check in (load_backend(model=net.model), restored):
            fc = calculate(atoms, check)
            np.testing.assert_array_equal(expected.R, fc.R)
            np.testing.assert_allclose(expected.B, fc.B, atol=1e-11, rtol=0)
            np.testing.assert_allclose(expected.forces, fc.forces, atol=1e-11, rtol=0)
            self.assertAlmostEqual(
                expected.metadata["energy_eV"], fc.metadata["energy_eV"], places=10
            )


@unittest.skipUnless(importlib.util.find_spec("mace"), "requires MACE extra")
class NativeMACE(_Fixture):
    def test_native_serializers_and_wrapped_modules(self):
        import torch

        from tests._models import architecture

        model, head = architecture(1)
        for zipped, protocol in ((False, 2), (False, 4), (True, 5)):
            with self.subTest(zipped=zipped, protocol=protocol):
                torch.save(
                    {"model": model, "epoch": 3},
                    self.path,
                    pickle_protocol=protocol,
                    _use_new_zipfile_serialization=zipped,
                )
                pin = hashlib.sha256(self.path.read_bytes()).hexdigest()
                info = identify(self.path)
                self.assertEqual((info["backend"], info["format"]), ("mace", "torch-module"))
                private = load_backend(self.path, sha256=pin, head=head).model
                self.assertIsNot(private, model)
                self.assertEqual(model.state_dict().keys(), private.state_dict().keys())
                for key, value in private.state_dict().items():
                    self.assertTrue(torch.equal(value, model.state_dict()[key]), key)

    @staticmethod
    def cuda_program():
        """Generate a real nested TorchScript storage with a CUDA device tag on CPU."""
        import torch

        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(torch.nn.Linear(2, 1)), buffer)
        target = io.BytesIO()
        with ZipFile(buffer) as source, ZipFile(target, "w") as output:
            for item in source.infolist():
                raw = source.read(item)
                if item.filename.endswith("/data.pkl"):
                    # TorchScript uses unframed protocol 2 BINUNICODE for device tags.
                    before = b"X\x03\x00\x00\x00cpu"
                    if before not in raw:
                        raise AssertionError("TorchScript storage layout changed")
                    raw = raw.replace(before, b"X\x06\x00\x00\x00cuda:0")
                output.writestr(item, raw)
        return target.getvalue()

    def test_gpu_storage_and_legacy_double_on_cpu(self):
        import torch

        from mosaic import calculate, validate
        from tests._models import architecture
        from tests.test_families import example

        model, head = architecture(1)
        from e3nn.util.codegen import CodeGenMixin

        model.float()
        expected = [61.964672446250916 + i / 7 for i in range(len(model.interactions))]
        for layer, value in zip(model.interactions, expected, strict=True):
            del layer.avg_num_neighbors
            layer.avg_num_neighbors = value
        native_getstate = CodeGenMixin.__getstate__
        program = self.cuda_program()
        target = next(m for m in model.modules() if getattr(m, "__codegen__", None))

        def save_with_cuda(module):
            state = native_getstate(module)
            if module is target:
                state["__codegen__"]["storage_probe"] = program
            return state

        with patch.object(CodeGenMixin, "__getstate__", save_with_cuda):
            torch.save(model, self.path)
        before = self.path.read_bytes()
        digest = hashlib.sha256(before).hexdigest()
        loader = torch.jit.load
        initial = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
        with patch("torch.jit.load", wraps=loader) as loads:
            with self.assertRaisesRegex(ValueError, "execute code"):
                load_backend(self.path, device="cpu", head=head)
            loads.assert_not_called()
            net = load_backend(self.path, device="cpu", sha256=digest, head=head)
            self.assertGreater(loads.call_count, 1)
            for call in loads.call_args_list:
                self.assertEqual(call.kwargs.get("map_location"), "cpu")
            record = net.describe()["restoration"]
            self.assertEqual(record["nested_scripts_cpu"], loads.call_count)
            self.assertEqual(record["legacy_neighbor_scalars"], len(expected))
        self.assertEqual(os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"), initial)
        self.assertIs(torch.jit.load, loader)
        self.assertTrue(any(hasattr(m, "storage_probe") for m in net.model.modules()))
        self.assertTrue(all(t.device.type == "cpu" for t in net.model.state_dict().values()))
        self.assertEqual(
            [layer.avg_num_neighbors.item() for layer in net.model.interactions], expected
        )
        self.assertEqual(before, self.path.read_bytes())
        live = load_backend(model=model, head=head)
        self.assertEqual(
            [layer.avg_num_neighbors.item() for layer in live.model.interactions], expected
        )
        self.assertTrue(
            all(isinstance(layer.avg_num_neighbors, float) for layer in model.interactions)
        )
        fc = calculate(example(), net)
        # The previous version did not include these diagnostic counts.
        fc.metadata.pop("restoration", None)
        self.assertTrue(validate(fc, net, method="direct")["passed"])

    def test_missing_layer_values_are_not_guessed(self):
        import numpy as np
        import torch
        from mace.tools.scripts_utils import convert_to_json_format, extract_config_mace_model

        from mosaic import calculate
        from tests._models import architecture
        from tests.test_families import example

        model, head = architecture(1)
        values = [3.25 + i / 7 for i in range(len(model.interactions))]
        for layer, value in zip(model.interactions, values, strict=True):
            layer.avg_num_neighbors.fill_(value)
        config = convert_to_json_format(extract_config_mace_model(model))
        state = {
            "module." + k: t
            for k, t in model.state_dict().items()
            if not k.endswith(".avg_num_neighbors")
        }
        torch.save({"model_state": state, "config": {}}, self.path)
        pin = hashlib.sha256(self.path.read_bytes()).hexdigest()
        options = {"sha256": pin, "head": head}
        with self.assertRaisesRegex(ValueError, "original architecture"):
            load_backend(self.path, **options)
        with self.assertRaisesRegex(ValueError, "layer normalizations"):
            load_backend(self.path, config=config, **options)
        with self.assertRaisesRegex(ValueError, "positive normalization"):
            load_backend(self.path, config={**config, "avg_num_neighbors": values[:-1]}, **options)
        expected = calculate(example(), model=model, head=head)
        path = self.root / "constructor.json"
        path.write_text(json.dumps({**config, "avg_num_neighbors": values}))
        for args in ({"config": path}, {"template": model}):
            net = load_backend(self.path, **args, **options)
            self.assertEqual(net.describe()["conversion"]["neighbor_values"], values)
            fc = calculate(example(), net)
            np.testing.assert_array_equal(fc.R, expected.R)
            np.testing.assert_allclose(fc.B, expected.B, atol=1e-11, rtol=0)
        state["module.interactions.0.avg_num_neighbors"] = torch.tensor(3.25)
        with self.assertRaisesRegex(ValueError, "incompatible state"):
            load_backend(state, template=model, head=head)

    def test_bad_native_normalization_and_no_leaking_hooks(self):
        import torch

        from tests._models import architecture

        model, head = architecture(1)
        layer = model.interactions[0]
        for legacy in (False, True):
            if legacy:
                del layer.avg_num_neighbors
                layer.avg_num_neighbors = float("nan")
            else:
                layer.avg_num_neighbors.fill_(0)
            torch.save(model, self.path)
            before = torch.jit.load
            with self.assertRaisesRegex(ValueError, "normalization"):
                load_backend(self.path, trust_checkpoint=True, head=head)
            self.assertIs(before, torch.jit.load)
