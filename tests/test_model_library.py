"""Non-executing inventory, snapshot identity and mosaic.cli/1, with NumPy alone."""

import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from mosaic import IFCs, checkpoints, execution_summary, identify, models
from mosaic._accelerate import Unsupported
from mosaic.cli import main

ROOT = Path(__file__).resolve().parents[1]


class _Probe:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


def _write(path, *words):
    with ZipFile(path, "w") as archive:
        archive.writestr("model/data.pkl", pickle.dumps(list(words), protocol=4))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Library(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, MOSAIC_MODEL_DIR=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def json(self, *args, code=None):
        argv = [*map(str, args), "--json"]
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            if code is None:
                main(argv)
            else:
                with self.assertRaises(SystemExit) as status:
                    main(argv)
                self.assertEqual(status.exception.code, 2)
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        data = json.loads(out.getvalue())
        self.assertEqual(data["schema"], "mosaic.cli/1")
        self.assertEqual(data["command"], " ".join(argv[:2]) if argv[0] == "models" else argv[0])
        self.assertNotIn("Traceback", err.getvalue())
        if code is None:
            self.assertTrue(data["ok"])
            self.assertIsNone(data["error"])
            return data["result"]
        self.assertIsNone(data["result"])
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"]["code"], code, data)
        self.assertTrue(data["error"]["hint"])
        return data["error"]["message"]

    def test_directory_priority_and_no_creation(self):
        with patch.dict(
            os.environ,
            {"XDG_DATA_HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root)},
            clear=True,
        ):
            expected = self.root / "mosaic" / "models"
            self.assertEqual(models.model_directory(), expected)
            self.assertIn(str(expected), self.json("models", "list", code="path_not_found"))
            self.assertFalse(expected.exists())
        self.assertEqual(models.model_directory(), self.root)
        other = self.root / "other"
        other.mkdir()
        (self.root / "abc").touch()
        self.assertEqual(
            self.json("models", "list", "--model-dir", other),
            {"model_dir": str(other), "entries": []},
        )
        self.assertEqual(len(self.json("models", "list")["entries"]), 1)
        self.json("models", "info", "missing", code="model_not_found")

    def test_no_execution_even_in_fresh_process(self):
        marker = self.root / "executed"
        digest = _write(
            self.root / "fit", "mace.modules.models", "_modules", "_parameters", _Probe(marker)
        )
        # A fresh interpreter also checks import-time behavior in a full ML environment.
        program = """
import sys
from mosaic.cli import main
main(sys.argv[1:])
assert not {'torch','mace','sevenn','nequip','ase','safetensors'}.intersection(sys.modules)
"""
        for args in (["list"], ["info", "sha256:" + digest]):
            run = subprocess.run(
                [sys.executable, "-c", program, "models", *args, "--json"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertTrue(json.loads(run.stdout)["ok"])
            self.assertFalse(marker.exists())
        (entry,) = models.discover()
        with patch("mosaic.backends.import_module") as constructor:
            for forged in (
                entry,
                replace(entry, authorization="catalogued", model_id="mace-omat-0-medium"),
            ):
                with self.assertRaisesRegex(ValueError, "execute code"):
                    forged.load()
            with self.assertRaisesRegex(ValueError, "mismatch"):
                entry.load(sha256="0" * 64, trust_checkpoint=True)
            with self.assertRaisesRegex(ValueError, "appears to be"):
                entry.load(backend="nequip", sha256=digest)
            constructor.assert_not_called()
        self.assertFalse(marker.exists())

    def test_mixed_read_only_and_duplicate_paths(self):
        original = self.root / "renamed.zip"
        digest = _write(original, "mace.modules.models", "_modules", "_parameters")
        (self.root / "copy").write_bytes(original.read_bytes())
        _write(self.root / "mixed", "mace.modules.models", "nequip.nn.graph_model")
        (self.root / "corrupt").write_bytes(b"PK\x03\x04broken")
        (self.root / "note").write_text("no weights")
        (self.root / "link").symlink_to(self.root, target_is_directory=True)
        if hasattr(os, "mkfifo"):
            os.mkfifo(self.root / "pipe")
        header = b'{"distance_expansion.offset":{},"interactions.0.conv.lin1.weight":{}}'
        (self.root / "bare").write_bytes(len(header).to_bytes(8, "little") + header)
        before = sorted(self.root.iterdir())
        with (
            patch.dict(checkpoints._PINS["mace"], {digest: "MACE-OMAT-0-medium"}),
            patch("mosaic.models.version", side_effect=models.PackageNotFoundError),
        ):
            self.root.chmod(0o555)
            try:
                entries = models.discover()
                self.assertEqual(entries, models.discover())
                self.assertEqual(before, sorted(self.root.iterdir()))
                by_name = {e.paths[0].name: e for e in entries}
                known = models.resolve("mace-omat-0-medium")
                self.assertEqual(known.paths, (self.root / "copy", original))
                self.assertEqual(known, models.resolve("sha256:" + digest[:12]))
                self.assertEqual(known.runtime, "missing")
                self.assertIn("mace-torch", known.missing_dependencies)
                self.assertEqual(known.authorization, "catalogued")
                item = self.json("models", "info", known.model_id)["entry"]
                self.assertEqual(item["eligibility"], "unchecked")
                self.assertIsNone(item["actual_engine"])
                self.assertEqual(len(item["paths"]), 2)
                self.assertEqual(by_name["mixed"].recognition, "ambiguous")
                with self.assertRaisesRegex(ValueError, "ambiguous checkpoint"):
                    by_name["mixed"].load(trust_checkpoint=True)
                self.assertEqual(by_name["note"].recognition, "unrecognized")
                self.assertEqual(by_name["bare"].family, "schnet")
                self.assertIn("safetensors", by_name["bare"].missing_dependencies)
                self.assertIn("--template", by_name["bare"].reason)
                self.assertEqual(by_name["link"].recognition, "unreadable")
                self.assertEqual(by_name["corrupt"].recognition, "unreadable")
                with self.assertRaisesRegex(models.SelectionError, "invalid checkpoint"):
                    by_name["corrupt"].load()
            finally:
                self.root.chmod(0o755)

    def test_no_arbitrary_choice_and_stale_file(self):
        path = self.root / "fit"
        digest = _write(path, "mace.modules.models")
        (old,) = models.discover()
        path = path.rename(self.root / "new")
        self.assertEqual(old.model_id, models.discover()[0].model_id)
        other = _write(self.root / "another", "mace.modules.models", "different")
        with patch.dict(checkpoints._PINS["mace"], {digest: "alias", other: "Alias"}):
            with self.assertRaisesRegex(models.SelectionError, "Ambiguous model"):
                models.resolve("alias")
            self.assertEqual(models.resolve("sha256:" + other).paths[0].name, "another")
            self.json("models", "info", "alias", code="ambiguous_model")
        selected = models.resolve(old.model_id)
        _write(path, "nequip.nn.graph_model")
        with patch("mosaic.backends.import_module") as construct:
            with self.assertRaisesRegex(ValueError, "changed since discovery"):
                selected.load(trust_checkpoint=True)
            with (
                patch("mosaic.cli._as_crystal", return_value=object()),
                patch("mosaic.models.resolve", return_value=selected),
            ):
                self.json(
                    "plan",
                    "cell",
                    "--model",
                    selected.model_id,
                    "--trust-checkpoint",
                    code="model_changed",
                )
            construct.assert_not_called()
        with self.assertRaisesRegex(models.SelectionError, "No model"):
            models.resolve(old.model_id)

    def test_incomplete_bundle_and_renamed_index(self):
        folder = self.root / "bundle"
        folder.mkdir()
        marker = self.root / "executed"
        _write(folder / "aaa", "node_embedding.linear", _Probe(marker))
        index = folder / "zzz.renamed"
        index.write_text(
            json.dumps(
                {
                    "weight_map": {
                        "node_embedding.linear": "aaa",
                        "products.0.symmetric_contractions": "bbb",
                    }
                }
            )
        )
        config = folder / "config.json"
        config.write_text('{"cutoff":3.0}')
        (broken,) = models.discover()
        self.assertEqual(broken.recognition, "unreadable")
        self.assertIn("bbb", broken.reason)
        _write(folder / "bbb", "products.0.symmetric_contractions")
        (bundle,) = models.discover()
        self.assertEqual(bundle.sha256, identify(index)["sha256"])
        self.assertEqual(bundle.format, "torch-index")
        self.assertEqual(bundle.family, "mace")
        self.assertEqual(bundle.members, ("aaa", "bbb", "config.json", "zzz.renamed"))
        with self.assertRaisesRegex(ValueError, "unknown checkpoint"):
            bundle.load()
        config.write_text('{"cutoff":3.4}')
        with self.assertRaisesRegex(ValueError, "changed since discovery"):
            bundle.load(trust_checkpoint=True)
        self.assertNotEqual(bundle.model_id, models.discover()[0].model_id)
        self.assertFalse(marker.exists())

    def test_native_checkpoint_with_reserved_filename(self):
        single = self.root / "pytorch_model.bin"
        digest = _write(single, "mace.modules.models", "_modules", "_parameters")
        for name in ("pytorch_model.bin", "model.safetensors.index.json"):
            single = single.rename(self.root / name)
            (entry,) = models.discover()
            self.assertEqual(entry.family, "mace")
            self.assertEqual(entry.sha256, digest)

    def test_unreadable_member_does_not_hide_neighbor(self):
        (self.root / "good").write_bytes(b"unknown")
        denied = self.root / "denied"
        denied.touch()
        original = Path.open

        def selective_open(path, *a, **kw):
            if path == denied:
                raise PermissionError("denied")
            return original(path, *a, **kw)

        with patch.object(Path, "open", selective_open):
            entries = models.discover()
        self.assertEqual({e.recognition for e in entries}, {"unrecognized", "unreadable"})
        self.assertIn("denied", [e.reason for e in entries])

    def test_standard_bundle_and_tace(self):
        _write(
            self.root / "pytorch_model.bin",
            "readout_fn.representation.x",
            "readout_fn.atomic_numbers",
        )
        (self.root / "config.json").write_text('{"cutoff":6.0}')
        (entry,) = models.discover()
        self.assertEqual(entry.sha256_kind, "bundle")
        self.assertEqual(entry.sha256, identify(self.root)["sha256"])
        self.assertEqual(entry.authorization, "sha256_required")
        with self.assertRaisesRegex(ValueError, "trusted SHA-256"):
            entry.load(trust_checkpoint=True)

    def test_selector_errors_and_environment_independence(self):
        file = self.root / "private"
        digest = _write(file, "mace.modules.models")
        (entry,) = models.discover()
        self.assertIn(
            "--model",
            self.json(
                "plan",
                "cell",
                "--checkpoint",
                file,
                "--model",
                entry.model_id,
                code="invalid_argument",
            ),
        )
        self.json("build", "cell", "out", "--model-dir", self.root, code="invalid_argument")
        self.json("plan", "cell", "--device", code="invalid_argument")
        self.json("plan", "cell", "--model", "first", "--model", "other", code="invalid_argument")
        self.json(
            "plan",
            "cell",
            "--model",
            entry.model_id,
            "--backend",
            "nequip",
            code="backend_mismatch",
        )
        self.json("build", "cell", file, code="output_exists")
        with (
            patch("mosaic.cli._as_crystal", return_value=object()),
            patch(
                "mosaic.backends.import_module", side_effect=ImportError("mock dependency")
            ) as imported,
        ):
            self.json("plan", "cell", "--model", entry.model_id, code="authorization_required")
            self.json(
                "plan",
                "cell",
                "--model",
                entry.model_id,
                "--sha256",
                "0" * 64,
                code="digest_mismatch",
            )
            imported.assert_not_called()
            error = self.json(
                "plan",
                "cell",
                "--model",
                entry.model_id,
                "--sha256",
                digest,
                code="missing_dependency",
            )
            self.assertIn("mace", error)
            with patch.dict(os.environ, MOSAIC_MODEL_DIR="bad", MOSAIC_CHECKPOINT=str(file)):
                self.json("plan", "cell", code="authorization_required")
                self.json("plan", "cell", "--checkpoint", file, code="authorization_required")

    def test_json_weight_free_and_diagnostic_streams(self):
        forecast = {
            "engine": "tace",
            "backend": "mosaic.tace",
            "acceleration_status": "unchecked",
            "acceleration_reason": "weight-free estimate",
            "output_bytes": 72,
        }

        def noisy(*args, **kwargs):
            print("diagnostic")
            return forecast

        with patch.dict(os.environ, {}, clear=True), patch("mosaic.cli.plan", side_effect=noisy):
            result = self.json("plan", "cell")
            self.assertIsNone(result["actual_engine"])
            self.assertIsNone(result["planned_engine"])
            self.assertIsNone(result["model_id"])
            self.assertEqual(result["eligibility"], "unchecked")
            self.assertIn("weight-free", result["acceleration_reason"])
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("mosaic.cli.plan", side_effect=Unsupported("strict refusal")),
        ):
            self.assertIn("strict refusal", self.json("plan", "cell", code="ineligible"))
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("mosaic.cli.plan", return_value=dict(forecast, cutoff_gap_A_capped=float("nan"))),
        ):
            self.json("plan", "cell", code="invalid_argument")

    def test_optimization_reports_are_specific_to_each_plan_and_build(self):
        fc = IFCs.load(ROOT / "mosaic/data/la.mace.ifc.npz")
        cases = (
            (
                "Signed symmetry",
                {
                    "symmetry_method": "signed-joint-links",
                    "group": 8,
                    "orbit_sites": 5,
                    "orbit_edges": 74,
                    "signed_transform": "cuda-gather",
                },
            ),
            ("Split derivatives", {"edge_derivatives": "torch"}),
            (
                "Split + grouped sites",
                {
                    "edge_derivatives": "cpu",
                    "site_batch": 4,
                    "site_layers": [1],
                    "site_variant": "composed",
                    "reduced_polynomial": True,
                    "cpu_threads": 8,
                    "native_threads": 4,
                },
            ),
            ("Fused scatter", {"fused_scatter": True}),
            ("CUDA receiver lists", {"fused_scatter": "cuda-receiver-lists"}),
        )
        for label, details in cases:
            with self.subTest(label=label):
                with patch.dict(fc.metadata, details):
                    for value in (fc.metadata, fc):
                        report = models.execution_report(value)
                        self.assertEqual(report["optimization"], label)
                        self.assertIn(label, execution_summary(value))
                        self.assertEqual({k: report[k] for k in details}, details)
                self.assertNotIn("optimization", models.execution_report(fc))

    def test_simulated_cuda_records_and_stale_plan(self):
        # Only reporting is simulated here. Neither torch nor CUDA is needed.
        fields = {
            "backend": "mosaic.nequip",
            "engine": "gpu-nequip",
            "device": "cuda:0",
            "acceleration_status": "selected",
            "budget_bytes": 1024,
            "fused_scatter": "cuda-receiver-lists",
            "release_engine": "graph",
        }
        planned = models.execution_report(fields)
        self.assertEqual(planned["execution_kind"], "specialized_cuda")
        self.assertEqual(planned["memory"]["budget_bytes"], 1024)
        self.assertEqual(planned["release_engine"], "graph")
        self.assertEqual(planned["optimization"], "CUDA receiver lists")
        self.assertIsNone(planned["actual_engine"])
        fc = IFCs.load(ROOT / "mosaic/data/la.mace.ifc.npz")
        fc.metadata.update(
            engine="graph",
            device="cuda:0",
            row_engine="copies",
            acceleration_status="fallback",
            acceleration_fallback="changed budget",
        )
        report = models.execution_report(fc)
        self.assertIsNone(report["planned_engine"])
        self.assertEqual(report["actual_engine"], "graph")
        self.assertEqual(report["row_engine"], "copies")
        self.assertEqual(report["execution_kind"], "ordinary_cuda")
        self.assertEqual(report["fallback_reason"], "changed budget")
        self.assertNotIn("optimization", report)
        self.assertNotIn("fused_scatter", report)

    def test_resolved_tace_baseline_preserves_identity(self):
        class Baseline:
            name = "tace"

            def describe(self):
                return {
                    "sha256": checkpoints.TACE_OAM_L,
                    "sha256_kind": "file",
                    "convention": "legacy",
                }

            def plan(self, crystal):
                return {
                    "backend": "mosaic.tace",
                    "device": "cpu",
                    "engine": "tace",
                    "acceleration_status": "off",
                }

            def build(self, crystal):
                raise AssertionError("planning should never build IFCs")

        crystal = IFCs.load(ROOT / "mosaic/data/la.mace.ifc.npz").crystal
        forecast = models.plan(crystal, Baseline())
        self.assertEqual(forecast["model_id"], "tace-oam-l")
        report = models.execution_report(forecast)
        self.assertEqual(report["variant"]["convention"], "legacy")
        self.assertEqual(report["sha256"], checkpoints.TACE_OAM_L)
        self.assertIsNone(report["actual_engine"])
