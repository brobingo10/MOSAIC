"""Installation-independent checks of the two TUI entry points."""

import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from mosaic import _tui, cli


class TestTerminal(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, MOSAIC_MODEL_DIR=""))
        self.settings = self.enterContext(patch("mosaic._settings.read", return_value={}))

    def test_saved_folder_and_overrides(self):
        self.settings.return_value = {"model_dir": "/library with spaces"}
        self.assertEqual(self.launch([])[:2], ["--model-dir", "/library with spaces"])
        self.assertEqual(self.launch(["--model-dir=other"])[2:], ["--model-dir=other"])
        with patch.dict(os.environ, MOSAIC_MODEL_DIR="/temporary"):
            self.assertNotIn("--model-dir", self.launch([]))

    def launch(self, args):
        with (
            patch("mosaic._tui.Path.is_file", return_value=True),
            patch("mosaic._tui.os.execv") as execute,
        ):
            cli.main(["tui", *args])
        execute.assert_called_once()
        binary, command = execute.call_args.args
        self.assertEqual(binary.name, "_mosaic_tui")
        self.assertEqual(command[0], "mosaic-tui")
        return command[1:]

    def test_environment_and_passthrough(self):
        args = ["--no-images", "--output-dir", "folder a", "--", "--python"]
        with patch.object(sys, "executable", "/venv with spaces/bin/python"):
            self.assertEqual(self.launch(args), ["--launcher-python", sys.executable, *args])

    def test_overrides(self):
        for args in (["--python=/env/bin/python"], ["--mosaic", "/env a/bin/mosaic"]):
            self.assertEqual(self.launch(args), args)

    def test_saved_figure_path(self):
        for name in ("my plots/bands.svg", "my plots/dispersion.png"):
            self.assertEqual(self.launch([name]), ["--launcher-python", sys.executable, name])

    def test_missing_binary(self):
        with (
            patch("mosaic._tui.Path.is_file", return_value=False),
            self.assertRaisesRegex(SystemExit, "no native MOSAIC TUI"),
        ):
            _tui.main([])

    def test_help(self):
        out = StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as result:
            cli.main(["--help"])
        self.assertEqual(result.exception.code, 0)
        self.assertIn("mosaic tui --example", out.getvalue())
