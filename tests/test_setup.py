"""Model folders, explicit trust and selection without ML packages or downloads."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mosaic import BACKENDS, _settings, cli, models
from mosaic import _environments as env


class Setup(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(
            patch.dict(
                os.environ,
                XDG_CONFIG_HOME=str(self.root / "config"),
                XDG_DATA_HOME=str(self.root / "data"),
                MOSAIC_MODEL_DIR="",
            )
        )

    def run_json(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            cli.main([*map(str, args), "--json"])
        response = json.loads(out.getvalue())
        self.assertTrue(response["ok"])
        return response["result"]

    def test_setup_is_shared_and_overridable(self):
        folder = self.root / "my models"
        self.run_json("setup", folder)
        self.assertEqual(models.model_directory(), folder)
        self.assertEqual(self.run_json("models", "list")["model_dir"], str(folder))
        other = self.root / "other"
        other.mkdir()
        with patch.dict(os.environ, MOSAIC_MODEL_DIR=str(other)):
            self.assertEqual(models.model_directory(), other)
            self.assertEqual(models.model_directory(folder), folder)
        self.run_json("setup", "--env-root", other, "--torch", "cpu")
        self.assertEqual(models.model_directory(), folder)
        self.assertEqual(self.run_json("setup", "--reset-model-dir")["env_roots"], [str(other)])
        self.assertEqual(models.model_directory(), self.root / "data/mosaic/models")
        self.assertTrue(folder.is_dir())
        self.assertEqual(self.run_json("setup", "--reset-envs")["env_roots"], [])

    def test_bad_folder_preserves_settings(self):
        self.run_json("setup", "--model-dir", self.root / "one")
        path = _settings.config_file()
        before = path.read_bytes()
        with self.assertRaises(OSError):
            _settings.setup(cli._parser().parse_args(["setup", str(path)]))
        self.assertEqual(path.read_bytes(), before)

    def test_all_families_have_an_install_profile(self):
        with patch.object(models, "_package_version", return_value=None):
            for family in (*BACKENDS, "allegro"):
                with self.subTest(family=family):
                    report = env.choose(family, weights=True)
                    self.assertEqual(report["source"], "missing")
                    names = {r.name for r in env._requirements(report["extras"])}
                    self.assertTrue({"torch", "safetensors", "numpy", "ase"} <= names)
                    if family == "tece":
                        self.assertIn("tace", names)
                    if family == "allegro":
                        self.assertIn("nequip-allegro", names)

    def test_reuse_known_compatible_runtime(self):
        roots = self.root / "trusted"
        for name in ("a", "b"):
            venv = roots / name
            python = env._python(venv)
            python.parent.mkdir(parents=True)
            python.touch()
            (venv / "pyvenv.cfg").touch()
        self.run_json("setup", "--env-root", roots)

        def metadata(python, names):
            result = dict.fromkeys(names, "1.0")
            result["mace-torch"] = "0.3.17"
            result["e3nn"] = "0.4.4" if python == env._python(roots / "b") else "0.6.0"
            return result

        with (
            patch.object(models, "_package_version", return_value=None),
            patch.object(env, "_probe", side_effect=metadata),
            patch.object(env, "_create") as installer,
        ):
            self.assertEqual(self.run_json("env", "mace", "--create")["python"], str(python))
            installer.assert_not_called()

    def test_no_install_on_probe_or_execution_from_the_model_folder(self):
        models_dir = self.root / "models"
        self.run_json("setup", models_dir)
        marker = env._python(models_dir)
        marker.parent.mkdir(parents=True)
        marker.touch()
        (models_dir / "pyvenv.cfg").touch()
        partial = _settings.data_dir() / "envs/mace-cpu/env-unfinished"
        env._python(partial).parent.mkdir(parents=True)
        env._python(partial).touch()
        self.run_json("setup", "--torch", "cpu")
        with (
            patch.object(models, "_package_version", return_value=None),
            patch.object(env, "_probe") as probe,
            patch.object(env, "_create") as create,
        ):
            self.assertIsNone(self.run_json("env", "mace")["python"])
            probe.assert_not_called()
            create.assert_not_called()

    def test_switch_preserves_arguments_and_never_grants_trust(self):
        digest = "a" * 64
        entry = models.ModelEntry(
            model_id="sha256:" + digest,
            display_name="model",
            paths=(self.root / "test",),
            family="mace",
            format="mace-torchscript",
            sha256=digest,
            recognition="recognized",
        )
        argv = ["plan", "cell", "--model", entry.model_id, "--head", "Default", "--json"]
        result = {
            "python": "/venv with spaces/bin/python",
            "driver": "/driver",
            "source": "registered",
        }
        with (
            patch.dict(os.environ, MOSAIC_ENV="auto"),
            patch.object(models, "resolve", return_value=entry),
            patch.object(env, "choose", return_value=result) as choose,
            patch.object(os, "execv") as switch,
        ):
            for flags in ([], ["--sha256", "b" * 64]):
                env.route(cli._parser().parse_args(argv + flags), argv + flags)
            choose.assert_not_called()
            argv.extend(["--sha256", digest])
            env.route(cli._parser().parse_args(argv), argv)
            switch.assert_called_once_with(
                result["python"], [result["python"], "-I", "-B", "/driver", *argv]
            )
            with patch.dict(os.environ, MOSAIC_ENV="current"):
                env.route(cli._parser().parse_args(argv), argv)
            self.assertEqual(switch.call_count, 1)

    def test_failed_install_keeps_existing_environments(self):
        old = self.root / "old"
        old.mkdir()
        with (
            patch("venv.EnvBuilder.create"),
            patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "pip")),
            self.assertRaisesRegex(RuntimeError, "setup failed"),
        ):
            env._create(self.root, ("mace",), "cpu", {"torch"})
        self.assertEqual(list(self.root.iterdir()), [old])
