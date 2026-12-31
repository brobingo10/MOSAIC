"""Local library end-to-end checks. External catalog weights are opt-in."""

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mosaic
from mosaic import models
from mosaic.cli import main

CELL = Path(__file__).resolve().parents[1] / "examples/la.extxyz"


def cli(*args):
    with redirect_stdout(io.StringIO()) as stream:
        main(list(map(str, args)))
    return stream.getvalue()


class CatalogRoutes(unittest.TestCase):
    def compare(self, family, model_id, flag, value):
        source = Path(os.environ[family.upper() + "_CHECKPOINT"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "misleading.extension"
            shutil.copyfile(source, file)
            entry = models.resolve(model_id, model_dir=root)
            self.assertEqual(entry.authorization, "catalogued")
            self.assertEqual(entry.family, family)
            self.assertEqual(entry.runtime, "installed")
            options = {flag: value}
            if family == "sevennet":
                with self.assertRaisesRegex(ValueError, "choose a SevenNet modal"):
                    entry.load()
            direct = mosaic.load_backend(checkpoint=file, **options)
            named = models.load(model_id, model_dir=root, **options)
            self.assertEqual(named.describe(), direct.describe())
            self.assertEqual(named.describe()[flag], value)
            forecast = mosaic.plan(CELL, named)
            self.assertEqual(forecast, mosaic.plan(CELL, direct))
            expected = mosaic.calculate(CELL, direct)
            actual = mosaic.calculate(CELL, named)
            # Check ordered sites and signed integer translations, without
            # folding, taking absolute values or discarding small blocks.
            self.assertTrue(np.any(expected.R < 0))
            np.testing.assert_array_equal(actual.R, expected.R)
            np.testing.assert_allclose(actual.B, expected.B, rtol=0, atol=1e-12)
            np.testing.assert_allclose(actual.forces, expected.forces, rtol=0, atol=1e-12)
            plan = models.execution_report(forecast)
            build = models.execution_report(actual)
            self.assertIsNone(plan["actual_engine"])
            self.assertIsNone(build["planned_engine"])
            self.assertEqual(plan["planned_engine"], build["actual_engine"])
            self.assertEqual(build["actual_engine"], expected.metadata["engine"])
            for info in (plan, build):
                self.assertEqual(info["model_id"], model_id)
                self.assertEqual(info["sha256"], direct.sha256)
                self.assertEqual(info["variant"][flag], value)
                self.assertEqual(info["execution_kind"], "cpu")
                self.assertGreater(info["memory"]["output_bytes"], 0)
                self.assertEqual(
                    info["fallback_reason"], expected.metadata.get("acceleration_fallback")
                )
            if family == "mace":
                self.assertEqual(build["actual_engine"], "omat")
                for info in (plan, build):
                    self.assertEqual(info["acceleration_status"], "selected")
                    self.assertEqual(info["optimization"], "Split derivatives")
                    self.assertEqual(
                        info["edge_derivatives"], expected.metadata["edge_derivatives"]
                    )
                    self.assertIsNone(info["fallback_reason"])
                args = [
                    "plan",
                    CELL,
                    "--model",
                    model_id,
                    "--model-dir",
                    root,
                    "--acceleration",
                    "off",
                    "--json",
                ]
                auto = json.loads(cli(*args))["result"]
                explicit = json.loads(cli(*args, "--backend", "mace"))["result"]
                self.assertEqual(auto["planned_engine"], "omat")
                self.assertEqual(explicit["planned_engine"], "projected")
                self.assertEqual(explicit["acceleration_status"], "off")
                with (
                    self.assertRaisesRegex(ValueError, "CUDA device .* unavailable"),
                    patch("torch.cuda.is_available", return_value=False),
                ):
                    entry.load(device="cuda:0")
            with self.assertRaisesRegex(ValueError, "CUDA device required"):
                mosaic.plan(CELL, entry.load(acceleration="cuda", **options))
            for kwargs in ({"engine": "projected"}, {"acceleration": "off"}):
                override = mosaic.plan(CELL, entry.load(**kwargs, **options))
                self.assertEqual(
                    override, mosaic.plan(CELL, mosaic.load_backend(file, **kwargs, **options))
                )
                if "engine" in kwargs:
                    self.assertEqual(override["engine"], "projected")
                    self.assertIn("engine=projected", override["acceleration_reason"])
                else:
                    self.assertEqual(override["acceleration_status"], "off")
            print(
                f"{model_id} {flag}={value} plan={plan['planned_engine']} "
                f"build={build['actual_engine']} fallback={build['fallback_reason']} "
                f"max |ΔB|={np.max(np.abs(actual.B - expected.B)):.3g} eV/Å²",
                file=sys.stderr,
            )

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_LIBRARY_MACE") == "1", "opt in to MACE-OMAT")
    def test_mace(self):
        self.compare("mace", "mace-omat-0-medium", "head", "default")

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_LIBRARY_NEQUIP") == "1", "opt in to NequIP-S")
    def test_nequip(self):
        self.compare("nequip", "nequip-oam-s", "model_key", "sole_model")

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_LIBRARY_SEVENNET") == "1", "opt in to SevenNet-MF")
    def test_sevennet(self):
        self.compare("sevennet", "sevennet-mf-0", "modal", "PBE")


@unittest.skipUnless(
    all(find_spec(k) for k in ("mace", "torch", "ase", "matscipy")), "requires the mace extra"
)
class PrivateMace(unittest.TestCase):
    @unittest.skipUnless(find_spec("safetensors"), "requires weights extra")
    def test_single_file_weight_directory(self):
        from safetensors.torch import save_file

        from tests._models import architecture

        net, head = architecture(1)
        state = {k: v.contiguous().clone() for k, v in net.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(state, root / "model.safetensors")
            (entry,) = models.discover(root)
            self.assertEqual(entry.sha256_kind, "bundle")
            self.assertEqual(entry.extras, ("mace", "weights"))
            self.assertEqual(entry.recognition, "weights")
            backend = entry.load(trust_checkpoint=True, template=net, head=head)
            self.assertEqual(backend.describe()["head"], head)
            self.assertEqual(backend.describe()["sha256_kind"], "bundle")
            self.assertEqual(backend.sha256, entry.sha256)

    def test_private_multihead_and_template(self):
        import torch
        from ase.io import write

        from tests._models import _cell, architecture

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clear=False):
            library = Path(tmp) / "library"
            library.mkdir()
            source = library / "fit"
            net, head = architecture(1)
            torch.save(net, source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            cell, out = Path(tmp) / "cell.extxyz", Path(tmp) / "fc.npz"
            write(cell, _cell(2.30, [1.0, 1.05, 1.11]))
            os.environ["MOSAIC_MODEL_DIR"] = str(library)
            (entry,) = models.discover()
            self.assertEqual(entry.authorization, "required")
            with self.assertRaisesRegex(ValueError, "execute code"):
                entry.load()
            with self.assertRaisesRegex(ValueError, "one MACE head"):
                entry.load(sha256=digest)
            live = mosaic.load_backend(model=net, head=head)
            args = ["--model", entry.model_id, "--sha256", digest, "--head", head]
            self.assertEqual(json.loads(cli("describe", *args))["head"], head)
            with patch("mosaic.cli._plan_backend", side_effect=AssertionError):
                plan = json.loads(cli("plan", cell, *args, "--json"))["result"]
            self.assertEqual(plan["variant"], {"head": head})
            self.assertEqual(plan["sha256"], digest)
            self.assertIsNone(plan["actual_engine"])
            self.assertIn(entry.model_id, cli("plan", cell, *args, "--summary"))
            with redirect_stderr(io.StringIO()) as err:
                result = json.loads(cli("build", cell, out, *args, "--json"))["result"]
            self.assertIn("Model load", err.getvalue())
            self.assertEqual(result["model_id"], entry.model_id)
            self.assertEqual(result["output"], str(out))
            self.assertNotIn("B", result)
            actual = mosaic.IFCs.load(out)
            self.assertEqual(actual.metadata["model_id"], entry.model_id)
            self.assertEqual(result["actual_engine"], actual.metadata["engine"])
            self.assertEqual(result["actual_engine"], plan["planned_engine"])
            expected = mosaic.calculate(cell, live)
            np.testing.assert_array_equal(actual.R, expected.R)
            np.testing.assert_allclose(actual.B, expected.B, rtol=0, atol=1e-12)
            self.assertGreater(
                json.loads(cli("validate", out, *args, "--plan-only"))["reference_atoms"], 0
            )
            # The private template needs its own authorization, even when
            # the state is explicitly trusted.
            state = library / "bare"
            torch.save(net.state_dict(), state)
            state_id = "sha256:" + hashlib.sha256(state.read_bytes()).hexdigest()
            bare = [
                "describe",
                "--model",
                state_id,
                "--trust-checkpoint",
                "--template",
                source,
                "--head",
                head,
            ]
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                cli(*bare)
            self.assertIn("unknown checkpoint", err.getvalue())
            restored = json.loads(cli(*bare, "--template-sha256", digest))
            self.assertEqual(restored["head"], head)
            self.assertEqual(restored["model_id"], state_id)
