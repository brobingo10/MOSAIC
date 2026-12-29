"""First-install workflows, historical choices and reports shared by Python and CLI."""

import io
import json
import os
import pickle
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import mosaic
from mosaic.cli import main

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    with redirect_stdout(io.StringIO()) as out:
        main(list(map(str, args)))
    return out.getvalue()


class FirstUse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "demo.npz"

    def error(self, *args):
        with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
            cli(*args)
        self.assertEqual(caught.exception.code, 2)
        self.assertNotIn("Traceback", err.getvalue())
        return err.getvalue()

    def test_quickstart_and_archive_compatibility(self):
        loaded = "torch" in sys.modules
        cli("example", self.out)
        original = (ROOT / "mosaic/data/la.mace.ifc.npz").read_bytes()
        self.assertEqual(self.out.read_bytes(), original)
        report = json.loads(cli("inspect", self.out))
        self.assertEqual(report["atoms"], 4)
        self.assertIn("acceleration unrecorded", cli("inspect", self.out, "--summary"))
        self.assertNotIn("acceleration_status", report["metadata"])
        out = cli("phonons", self.out, "--q", 0, 0.375, 0.3125)
        self.assertIn("nu_12_THz", out)
        row = np.loadtxt(io.StringIO(out), delimiter=",", skiprows=1)
        self.assertAlmostEqual(row[3], -0.41437349, places=7)
        self.assertAlmostEqual(row[-1], 6.19144085, places=7)
        self.assertIn("new output path", self.error("example", self.out))
        self.assertIn(
            "new output path", self.error("phonons", self.out, "--mesh", 2, 2, 2, "-o", self.out)
        )
        self.assertEqual(self.out.read_bytes(), original)
        self.assertEqual("torch" in sys.modules, loaded)

    def test_discovery_does_not_load_models(self):
        loaded = "torch" in sys.modules
        listing = cli("backends")
        for name in mosaic.BACKENDS:
            self.assertIn(name, listing)
        self.assertIn("sevenn", listing)
        self.assertRegex(listing, r"tece\s+tace")
        self.assertIn("allegro", listing)
        self.assertEqual("torch" in sys.modules, loaded)

    def test_actionable_errors(self):
        self.assertIn(
            "repeat --q", self.error("phonons", self.out, "--q", 0, 0, 0, "--intervals", 2)
        )
        self.assertIn("positive integers", self.error("phonons", self.out, "--mesh", 0, 0, 0))
        with patch.dict(os.environ, {}, clear=True):
            self.assertIn("--checkpoint", self.error("describe", "--backend", "mace"))
            with self.assertRaisesRegex(ValueError, "mosaic backends"):
                mosaic.load_backend("typo")
        with self.assertRaisesRegex(ValueError, "either name or backend"):
            mosaic.load_backend("mace", backend="sevennet")
        with self.assertRaisesRegex(TypeError, "structure path"):
            mosaic.plan(None)
        with self.assertRaises(FileNotFoundError):
            mosaic.load_backend(str(self.out))
        self.out.write_text("wrong file")
        self.assertIn("mosaic example", self.error("inspect", self.out))

    def test_dependency_hint_after_authorization_only(self):
        with ZipFile(self.out, "w") as archive:
            archive.writestr("model/data.pkl", pickle.dumps(["mace.modules.models"]))
        with patch("mosaic.backends.import_module", side_effect=ImportError("missing")) as imported:
            self.assertIn("execute code", self.error("describe", "--checkpoint", self.out))
            self.assertIn(
                "mismatch",
                self.error(
                    "describe", "--checkpoint", self.out, "--sha256", "0" * 64, "--trust-checkpoint"
                ),
            )
            imported.assert_not_called()
            error = self.error("describe", "--checkpoint", self.out, "--trust-checkpoint")
            self.assertIn("python -m pip install '.[mace]'", error)

    def test_explicit_limits_report_errors(self):
        with patch("mosaic.cli.plan", side_effect=MemoryError("workspace too small")):
            self.assertIn(
                "workspace too small", self.error("plan", "cell.extxyz", "--workspace-bytes", 1)
            )

    @unittest.skipUnless(find_spec("ase"), "requires ASE")
    def test_structure_input_and_pbc(self):
        from mosaic.ifc import _as_crystal

        sample = (ROOT / "examples/la.extxyz").read_text()
        frame = self.out.with_suffix(".extxyz")
        frame.write_text(sample * 2)
        self.assertIn("single periodic frame", self.error("plan", frame))
        frame.write_text("1\nno cell\nSi 0 0 0\n")
        self.assertIn("pbc=True", self.error("plan", frame))
        frame.write_text(sample)
        self.assertEqual(len(_as_crystal(str(frame))), 4)
        unknown = frame.with_suffix(".unknown")
        unknown.write_text("wrong file type")
        self.assertIn("periodic ASE frame", self.error("plan", unknown))

    @unittest.skipUnless(find_spec("ase") and find_spec("matscipy"), "requires ASE and matscipy")
    def test_weight_free_plan_is_labelled(self):
        with patch.dict(os.environ, {}, clear=True):
            plan = json.loads(cli("plan", ROOT / "examples/la.extxyz"))
        self.assertEqual(plan["engine"], "tace")
        self.assertEqual(plan["acceleration_status"], "unchecked")
        self.assertIn("weight-free", mosaic.execution_summary(plan))


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class Defaults(unittest.TestCase):
    def test_legacy_families(self):
        from mosaic._trained import TrainedBackend

        # Use real option parsing, constructor defaults and policy configuration
        # without installing the three mutually incompatible native packages.
        for family, identifier in (
            ("nequip", "nequip.nn.graph_model"),
            ("sevennet", "sevenn.nn.sequential"),
            ("mace", "mace.modules.models"),
        ):
            adapter = type("Demo", (TrainedBackend,), {"name": family})
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "fit.pt"
                with ZipFile(source, "w") as f:
                    f.writestr("model/data.pkl", pickle.dumps([identifier]))
                auth = {"sha256": mosaic.identify(source)["sha256"]}

                def construct(name, file, options, family=family, adapter=adapter):
                    self.assertEqual(name, family)
                    return adapter(file, **options)

                with patch("mosaic.backends._construct", side_effect=construct):
                    for model in (
                        mosaic.load_backend(family, source, **auth),
                        mosaic.load_backend(source, **auth),
                        mosaic.load_backend(source, backend=family, **auth),
                        mosaic.load_backend(backend=family, checkpoint=source, **auth),
                    ):
                        self.assertEqual(model.engine, "auto")
                        self.assertEqual(model._policy.mode, "auto")
                    for opts in (
                        {"engine": "projected"},
                        {"row_batch": 3},
                        {"acceleration": "off"},
                    ):
                        old = mosaic.load_backend(family, source, **auth, **opts)
                        self.assertEqual(old.engine, "projected")
                        self.assertIsNone(old._policy)
                    strict = mosaic.load_backend(family, source, **auth, acceleration="cover")
                    self.assertEqual(strict.engine, "auto")
                    self.assertEqual(strict._policy.mode, "cover")
                    off = mosaic.load_backend(source, **auth, acceleration="off")
                    self.assertEqual(off.engine, "auto")
                    self.assertIsNone(off._policy)
                    explicit = mosaic.load_backend(
                        family, source, **auth, engine="auto", acceleration="off"
                    )
                    self.assertEqual(explicit.engine, "auto")
                    self.assertIsNone(explicit._policy)


@unittest.skipUnless(
    all(find_spec(pkg) for pkg in ("torch", "chgnet", "ase", "matscipy")), "requires chgnet extra"
)
class Tutorial(unittest.TestCase):
    def test_validate_structure_and_saved_paths(self):
        checkpoint = distribution("chgnet").locate_file(
            "chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
        )
        model = mosaic.load_backend(checkpoint)
        cell = ROOT / "examples/la.extxyz"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "new.npz"
            fc = mosaic.calculate(cell, model)
            fc.save(output)
            plan = mosaic.validate(output, model, plan_only=True)
            self.assertEqual(plan["acceleration_status"], "fallback")
            self.assertIn("point symmetry", mosaic.execution_summary(plan))
            self.assertEqual(
                plan["reference_atoms"],
                mosaic.validate(cell, model, plan_only=True)["reference_atoms"],
            )
            summary = cli("validate", output, "--checkpoint", checkpoint, "--summary")
            self.assertIn("Validation passed", summary)
            self.assertIn("Reference cells 1 | atoms per cell 36", summary)
            self.assertIn(mosaic.execution_summary(fc), summary)

    def test_pinned_silicon_plan_build_and_archive(self):
        from ase.build import bulk
        from ase.io import write

        source = distribution("chgnet").locate_file(
            "chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
        )
        self.assertEqual(mosaic.identify(source)["known_model"], "CHGNet-0.3.0")
        with tempfile.TemporaryDirectory() as tmp:
            cell = Path(tmp) / "Si.extxyz"
            out = cell.with_suffix(".npz")
            write(cell, bulk("Si", "diamond", a=5.43))
            args = ["--checkpoint", source]
            plan = json.loads(cli("plan", cell, *args))
            report = json.loads(cli("build", cell, out, "--backend", "chgnet", *args))
            saved = mosaic.IFCs.load(out)
            self.assertEqual(saved.metadata, report["metadata"])
            self.assertEqual(plan["device"], "cpu")
            self.assertEqual(plan["engine"], "invariant")
            self.assertEqual(plan["acceleration_status"], "selected")
            self.assertEqual(mosaic.execution_summary(saved), mosaic.execution_summary(plan))
            self.assertIn("engine invariant", cli("inspect", out, "--summary"))
            self.assertIn(
                "engine=graph", cli("plan", cell, *args, "--engine", "graph", "--summary")
            )
            self.assertIn(
                "acceleration off", cli("plan", cell, *args, "--acceleration", "off", "--summary")
            )
            self.assertEqual(saved.mesh_frequencies((8, 8, 8)).shape, (512, 6))
            np.testing.assert_allclose(
                saved.frequencies([0.5, 0, 0.5])[[0, -1]], [8.20517, 12.405205], atol=1e-5
            )
            with (
                patch("torch.cuda.is_available", return_value=False),
                self.assertRaisesRegex(ValueError, "--device cpu"),
            ):
                mosaic.load_backend(source, device="cuda")
