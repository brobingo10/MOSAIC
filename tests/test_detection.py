"""Content probes and authorization checks that require no ML dependencies."""

import hashlib
import importlib.util
import io
import json
import os
import pickle
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mosaic import identify, load_backend
from mosaic.checkpoints import _snapshot
from mosaic.cli import main


class _Probe:
    def __reduce__(self):
        return (Path.touch, (Path(os.environ["MOSAIC_TEST_MARKER"]),))


class Detection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name) / "misleading.nequip.zip"

    def _zip(self, **entries):
        with zipfile.ZipFile(self.file, "w") as f:
            for key, value in entries.items():
                f.writestr("arbitrary/" + key, value)

    def test_no_execution(self):
        marker = self.file.with_name("marker")
        with patch.dict(os.environ, MOSAIC_TEST_MARKER=str(marker)):
            blob = pickle.dumps(
                {
                    "payload": _Probe(),
                    "node_embedding.linear": 1,
                    "products.0.symmetric_contractions": 2,
                },
                protocol=4,
            )
        self._zip(**{"data.pkl": blob})
        loaded_torch = "torch" in sys.modules
        info = identify(self.file)
        self.assertEqual(info["backend"], "mace")
        self.assertTrue(info["requires_trust"])
        self.assertEqual(info["sha256"], hashlib.sha256(self.file.read_bytes()).hexdigest())
        with redirect_stdout(io.StringIO()) as output:
            main(["identify", str(self.file)])
        self.assertEqual(json.loads(output.getvalue()), info)
        for options, message in [
            ({}, "execute code"),
            ({"sha256": "0" * 64, "trust_checkpoint": True}, "mismatch"),
            ({"sha256": "1234"}, "64 hexadecimal"),
            ({"trust_checkpoint": 1}, "boolean"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                load_backend(checkpoint=self.file, **options)
        with self.assertRaisesRegex(ValueError, "appears to be"):
            load_backend("sevennet", self.file, sha256=info["sha256"])
        self.assertFalse(marker.exists())
        self.assertEqual(loaded_torch, "torch" in sys.modules)

    def test_snapshot_is_immutable_and_removed(self):
        self._zip(**{"model/package_metadata.txt": b"", "model/eager_model.pkl": b""})
        expected = self.file.read_bytes()
        digest = identify(self.file)["sha256"]
        with _snapshot(self.file, "auto", sha256=digest.upper()) as src:
            self.file.write_bytes(b"changed")
            self.assertEqual(src.backend, "nequip")
            self.assertTrue(src.path.name.endswith(".nequip.zip"))
            self.assertEqual(src.path.read_bytes(), expected)
        self.assertFalse(src.path.exists())
        with self.assertRaisesRegex(ValueError, "TACE requires a trusted SHA-256"):
            load_backend("tace", self.file, trust_checkpoint=True)

    def test_authorization_cannot_route_a_file(self):
        from mosaic.checkpoints import _PINS

        self._zip(**{"model/package_metadata.txt": b"", "model/eager_model.pkl": b""})
        info = identify(self.file)
        with patch.dict(_PINS["mace"], {info["sha256"]: "example"}):
            self.assertEqual(identify(self.file), info)
            with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
                load_backend(checkpoint=self.file)

    def test_tace_authorization(self):
        keys = ["readout_fn.atomic_numbers", "readout_fn.representation.interactions.0.alpha"]
        self._zip(**{"data.pkl": pickle.dumps(keys)})
        digest = identify(self.file)["sha256"]
        for family in ("auto", "tace"):
            with self.assertRaisesRegex(ValueError, "trusted SHA-256"):
                load_backend(family, self.file)
            with self.assertRaisesRegex(ValueError, "trusted SHA-256"):
                load_backend(family, self.file, trust_checkpoint=True)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_backend(family, self.file, sha256="0" * 64)
            with _snapshot(self.file, family, sha256=digest) as authorized:
                self.assertEqual(authorized.backend, "tace")

    def test_unresolved(self):
        self.file.write_bytes(b"arbitrary")
        self.assertIsNone(identify(self.file)["backend"])
        with self.assertRaisesRegex(ValueError, "cannot identify"):
            load_backend(self.file, trust_checkpoint=True)
        mixed = ["nequip.nn.graph_model", "mace.modules.models"]
        self._zip(**{"data.pkl": pickle.dumps(mixed)})
        probe = identify(self.file)
        self.assertEqual(probe["candidates"], ["mace", "nequip"])
        self.assertIsNone(probe["backend"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            load_backend(checkpoint=self.file, trust_checkpoint=True)

    def test_formatted_archives(self):
        for fmt, family, fields in (
            ("torchscript", "graph", ["mosaic.json"]),
            ("torchscript", None, []),
            ("nequip-torchscript", "nequip", ["type_names", "r_max", "model_dtype"]),
            ("sevennet-deploy", "sevennet", ["chemical_symbols_to_index", "cutoff", "model_type"]),
            ("mace-torchscript", "mace", ["config.json"]),
            ("mace-torchscript", "mace", ["config.yaml"]),
            ("mace-torchscript", "mace", ["config.yml"]),
        ):
            entries = {
                "extra/" + k: b'{"interaction_cls":"...", "MLP_irreps":"..."}' for k in fields
            }
            self._zip(**entries, **{"constants.pkl": b""})
            info = identify(self.file)
            self.assertEqual((info["format"], info["backend"]), (fmt, family))

    def test_script_metadata_is_data_only(self):
        from mosaic import models

        marker = self.file.with_name("executed")
        with patch.dict(os.environ, MOSAIC_TEST_MARKER=str(marker)):
            fields = {"constants.pkl": b"", "data.pkl": pickle.dumps(_Probe())}
        loaded_torch = "torch" in sys.modules
        metadata = b'{"interaction_cls":"Residual", "MLP_irreps":"16x0e"}'
        self._zip(**fields, **{"extra/config.yaml": metadata})
        (entry,) = models.discover(self.file.parent)
        self.assertEqual((entry.family, entry.recognition), ("mace", "recognized"))
        self.assertEqual(entry.authorization, "required")
        self.assertIn("--head", entry.selection_flags)
        with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
            entry.load()
        self.assertEqual(loaded_torch, "torch" in sys.modules)
        self.assertFalse(marker.exists())

        self._zip(**fields, **{"extra/config.json": metadata, "extra/config.yaml": b"{}"})
        (entry,) = models.discover(self.file.parent)
        self.assertIsNone(entry.family)
        self.assertIn("Multiple TorchScript", entry.reason)
        with self.assertRaisesRegex(ValueError, "Multiple TorchScript"):
            entry.load()

    def test_mace_head_names_are_ordered_and_non_executing(self):
        from mosaic import models

        marker = self.file.with_name("executed")
        names = ["transfer 2", "Default", "a,b", "O'Brien"]
        config = {"interaction_cls": "Residual", "MLP_irreps": "16x0e"}
        for raw in (names, repr(names), repr(tuple(names))):
            self._zip(
                **{
                    "constants.pkl": b"",
                    "extra/config.yaml": json.dumps({**config, "heads": raw}),
                }
            )
            self.assertEqual(identify(self.file)["metadata"]["heads"], names)
            (entry,) = models.discover(self.file.parent)
            self.assertEqual(entry.metadata["heads"], names)
            with redirect_stdout(io.StringIO()) as out:
                main(
                    [
                        "models",
                        "info",
                        entry.model_id,
                        "--model-dir",
                        str(self.file.parent),
                        "--json",
                    ]
                )
            self.assertEqual(
                json.loads(out.getvalue())["result"]["entry"]["metadata"]["heads"], names
            )
        for bad in (
            ["same", "same"],
            [],
            ["good", 2],
            ["line\nbreak"],
            ["x" * 513],
            f"[__import__('pathlib').Path({str(marker)!r}).touch()]",
        ):
            self._zip(
                **{
                    "constants.pkl": b"",
                    "extra/config.json": json.dumps({**config, "heads": bad}),
                }
            )
            info = identify(self.file)
            self.assertEqual(info["backend"], "mace")
            self.assertNotIn("heads", info.get("metadata", {}))
        self.assertFalse(marker.exists())

    def test_heads_come_from_the_model_constructor_only(self):
        from mosaic import models

        state = {"node_embedding.linear.weight": 1, "products.0.symmetric_contractions.a": 2}
        names = ["high", "low"]
        with patch.dict(os.environ, MOSAIC_TEST_MARKER=str(self.file.with_name("marker"))):
            record = {
                "state_dict": state,
                "optimizer": {"heads": ["decoy"]},
                "payload": _Probe(),
                "hyper_parameters": {"model_kwargs": {"heads": names}},
            }
            for protocol in (2, 4, 5):
                for value in (names, tuple(names)):
                    record["hyper_parameters"]["model_kwargs"]["heads"] = value
                    self._zip(**{"data.pkl": pickle.dumps(record, protocol=protocol)})
                    self.assertEqual(identify(self.file)["metadata"]["heads"], names)
                    self.assertEqual(identify(record)["metadata"]["heads"], names)
            del record["hyper_parameters"]
            self._zip(**{"data.pkl": pickle.dumps(record)})
            self.assertNotIn("heads", identify(self.file).get("metadata", {}))
            record.update(state_dict={"nequip.model.Fitted": 0}, config={"heads": names})
            self._zip(**{"data.pkl": pickle.dumps(record)})
            (entry,) = models.discover(self.file.parent)
            self.assertEqual(entry.family, "nequip")
            self.assertNotIn("heads", entry.metadata)
            self.assertNotIn("--head", entry.selection_flags)
            with self.assertRaisesRegex(ValueError, "head requires the mace backend"):
                load_backend("nequip", checkpoint=self.file, head="low")
        self.assertFalse(self.file.with_name("marker").exists())

    def test_safetensors_and_bundle_head_metadata(self):
        spec = {"format": "mosaic.weights/1", "backend": "mace", "config": {"heads": ["B", "A"]}}
        header = json.dumps({"__metadata__": {"mosaic": json.dumps(spec)}}).encode()
        path = self.file.with_name("model.safetensors")
        path.write_bytes(len(header).to_bytes(8, "little") + header)
        for checkpoint in (path, path.parent):
            self.assertEqual(identify(checkpoint)["metadata"]["heads"], ["B", "A"])
        path.with_name("config.json").write_text(json.dumps({"heads": ["A", "B"]}))
        self.assertNotIn("heads", identify(path.parent).get("metadata", {}))

    def test_script_rejects_misleading_or_incomplete_configs(self):
        from mosaic import models
        from mosaic._bundle import MAX_HEADER

        fields = {"constants.pkl": b""}
        for config in (
            b'{"comment":"interaction_cls MLP_irreps"}',
            b'{"interaction_cls":"A","MLP_irreps":"B","MLP_irreps":"C"}',
            b"interaction_cls: A\nMLP_irreps: B",
            b'{"interaction_cls":"A","MLP_irreps":"B"}' + b" " * MAX_HEADER,
        ):
            self._zip(**fields, **{"extra/config.json": config})
            self.assertIsNone(identify(self.file)["backend"])
        self._zip(**fields, **{"code/__torch__/mace/modules/models.py": b""})
        (entry,) = models.discover(self.file.parent)
        self.assertEqual(entry.recognition, "unrecognized")
        self.assertIn("Re-export", entry.reason)
        self.assertEqual(identify(self.file)["reason"], entry.reason)

    def test_script_config_with_new_name_needs_corroborating_metadata(self):
        config = json.dumps(
            {
                "interaction_cls": "Residual",
                "MLP_irreps": "16x0e",
                "num_interactions": "2",
                "atomic_numbers": [6, 14],
                "r_max": "3.0",
            }
        )
        fields = {"constants.pkl": b"", "extra/architecture": config, "extra/revision": b"abc"}
        self._zip(**fields)
        self.assertIsNone(identify(self.file)["backend"])
        fields["code/__torch__/mace/modules/models/compiled.py"] = b""
        self._zip(**fields)
        self.assertEqual(identify(self.file)["backend"], "mace")
        self._zip(**fields, **{"extra/another": config})
        self.assertIn("Multiple TorchScript", identify(self.file)["reason"])

    def test_specific_script_contract_precedes_auxiliary_config(self):
        for family, names in (
            ("nequip", ("type_names", "r_max", "model_dtype")),
            ("sevennet", ("chemical_symbols_to_index", "cutoff", "model_type")),
            ("graph", ("mosaic.json",)),
        ):
            fields = {"extra/" + name: b"" for name in names}
            fields["extra/config.yaml"] = b'{"interaction_cls":"A","MLP_irreps":"B"}'
            self._zip(**fields, **{"constants.pkl": b""})
            self.assertEqual(identify(self.file)["backend"], family)

    def test_multiradius_and_attention_signatures(self):
        self._zip(**{"data.pkl": pickle.dumps(["unrelated.key"])})
        header = {
            "model_name": "prophet-06",
            "atomic_numbers": [6],
            "cutoffs": [2, 3],
            "n_layers": 2,
        }
        self.file.write_bytes(json.dumps(header).encode() + b"\n" + self.file.read_bytes())
        self.assertEqual(identify(self.file)["format"], "prophet-training")
        self.assertEqual(identify(self.file)["backend"], "prophet")
        keys = ["readout_fn.atomic_numbers", "readout_fn.representation.interactions.0.alpha"]
        self._zip(**{"data.pkl": pickle.dumps(keys)})
        self.assertEqual(identify(self.file)["backend"], "tace")
        self._zip(**{"data.pkl": pickle.dumps([*keys, "attn", "state_dict", "cfg"])})
        self.assertEqual(identify(self.file)["backend"], "tece")
        self.assertEqual(identify(self.file)["format"], "tece-training")

    def test_tensor_metadata_and_rejection(self):
        def header(meta):
            raw = json.dumps({"__metadata__": {"mosaic": json.dumps(meta)}}).encode()
            raw = raw.ljust(128)
            self.file.write_bytes(len(raw).to_bytes(8, "little") + raw)

        header({"format": "mosaic.weights/1", "backend": "schnet"})
        self.assertEqual(identify(self.file)["backend"], "schnet")
        header({"format": "mosaic.weights/1", "backend": "typo"})
        with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
            identify(self.file)
        self.file.write_bytes(b"PK\003\004corrupt")
        with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
            identify(self.file)

    def test_nonexecuting_weight_directory(self):
        # The two keys together identify MACE. Neither shard is sufficient alone.
        folder = self.file.parent
        keys = ["node_embedding.linear.weight", "products.0.symmetric_contractions.weight"]
        names = ["first.shard", "second.shard"]
        marker = folder / "executed"
        with patch.dict(os.environ, {"MOSAIC_TEST_MARKER": str(marker)}):
            for key, name in zip(keys, names, strict=True):
                with zipfile.ZipFile(folder / name, "w") as file:
                    file.writestr("checkpoint/data.pkl", pickle.dumps([key, _Probe()]))
        index = folder / "pytorch_model.bin.index.json"
        index.write_text(json.dumps({"weight_map": dict(zip(keys, names, strict=True))}))
        config = folder / "config.json"
        config.write_text('{"cutoff": 3.1}')
        with patch.dict(os.environ, {"MOSAIC_TEST_MARKER": str(marker)}):
            probe = identify(folder)
            self.assertEqual(probe, identify(index))
            self.assertEqual(probe["format"], "torch-index")
            self.assertEqual(probe["backend"], "mace")
            self.assertEqual(probe["sha256_kind"], "bundle")
            self.assertEqual(set(probe["members"]), {*names, index.name, config.name})
            with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
                load_backend(folder)
            with _snapshot(index, "auto", sha256=probe["sha256"]) as private:
                self.assertEqual(identify(private.path), probe)
                config.write_text('{"cutoff": 3.4}')
                self.assertEqual(identify(private.path), probe)
                self.assertNotEqual(identify(index)["sha256"], probe["sha256"])
            self.assertFalse(private.path.exists())
            self.assertFalse(marker.exists())
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_backend(str(folder), sha256=probe["sha256"])
        config.write_text('{"cutoff": 3.1}')
        with (folder / names[0]).open("ab") as stream:
            stream.write(b"extra byte")
        self.assertNotEqual(probe["sha256"], identify(folder)["sha256"])
        renamed = index.rename(self.file)
        self.assertEqual(identify(renamed)["backend"], "mace")

    def test_bad_weight_index(self):
        root = self.file.parent
        index = root / "model.safetensors.index.json"
        for name in ("", "../unsafe", "/absolute", "nested/shard", "a\\b", "missing"):
            index.write_text(json.dumps({"weight_map": {"one": name}}))
            with self.subTest(name=name), self.assertRaises(ValueError):
                identify(root)
        index.write_text('{"weight_map": {"a":"1","a":"2"}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            identify(root)
        index.write_text('{"weight_map": {"a":"model.safetensors.index.json"}}')
        with self.assertRaisesRegex(ValueError, "metadata"):
            identify(index)
        (root / "config.json").write_text('{"weight_map": {"a":"weights"}}')
        with self.assertRaisesRegex(ValueError, "config.json"):
            identify(root / "config.json")
        (root / "model.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "expected one"):
            identify(root)

    def test_tensor_size_overlaps_pickle_signature(self):
        for size in (123, 384, 640, 896, 1152, 1408):
            data = b'{"distance_expansion.offset":{},"interactions.0.conv.lin1.weight":{}}'
            self.file.write_bytes(size.to_bytes(8, "little") + data.ljust(size))
            self.assertEqual(identify(self.file)["format"], "safetensors")
            self.assertEqual(identify(self.file)["backend"], "schnet")
        self.file.write_bytes((999).to_bytes(8, "little") + data)
        with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
            identify(self.file)

    def test_environment_priority(self):
        self.file.write_bytes(b"not a model")
        with patch.dict(os.environ, {"MACE_CHECKPOINT": "a", "NEQUIP_CHECKPOINT": "b"}, clear=True):
            with self.assertRaisesRegex(ValueError, "MOSAIC_CHECKPOINT"):
                load_backend()
            with (
                patch.dict(os.environ, MOSAIC_CHECKPOINT=str(self.file)),
                self.assertRaisesRegex(ValueError, "cannot identify"),
            ):
                load_backend()
        with (
            patch.dict(os.environ, MACE_CHECKPOINT=str(self.file), clear=True),
            self.assertRaisesRegex(ValueError, "cannot identify"),
        ):
            load_backend()


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class TensorFiles(unittest.TestCase):
    def test_tace_uses_only_restricted_state_loading(self):
        import torch

        from mosaic._weights import _read

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fit.pt"
            torch.save({"state_dict": {"readout_fn.atomic_numbers": torch.tensor([6])}}, path)
            with _snapshot(path, "tace", sha256=identify(path)["sha256"]) as source:
                with patch("torch.load", wraps=torch.load) as loader:
                    _read(source)
                loader.assert_called_once_with(source.path, map_location="cpu", weights_only=True)

    @unittest.skipUnless(importlib.util.find_spec("tace"), "requires the TACE extra")
    def test_constructor_targets_are_restricted(self):
        from mosaic.tece import _construct

        for cfg in (
            {"_target_": "custom.Model"},
            {"kwargs": {"_target_": "custom.Model"}},
            {"wrapper": {"_target_": "custom.Wrapper"}},
            {"model": {}},
        ):
            params = {
                "cfg": cfg,
                "statistics": {},
                "target_property": ["energy"],
                "embedding_property": [],
            }
            with self.subTest(cfg=cfg), patch("tace.lightning.create_model") as factory:
                with self.assertRaisesRegex(ValueError, "model or wrapper"):
                    _construct(params, {})
                factory.assert_not_called()

    def test_raw_state_fingerprints(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            for name, fields in (
                ("mace", ["node_embedding.linear.weight", "products.0.symmetric_contractions.w"]),
                ("sevennet", ["onehot_to_feature_x.weight", "0_convolution.convolution.weight"]),
                ("nequip", ["edge_norm._rmax_recip", "convnet.layer1"]),
                ("chgnet", ["atom_conv_layers.0.weight", "bond_basis_expansion.weight"]),
                ("schnet", ["distance_expansion.offset", "interactions.0.conv.lin1.weight"]),
            ):
                data = {"module." + k: torch.zeros(1) for k in fields}
                for version in (True, False):
                    torch.save(data, path, _use_new_zipfile_serialization=version)
                    self.assertEqual(identify(path)["backend"], name)
