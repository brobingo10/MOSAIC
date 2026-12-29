"""The console and module entry points share one transport."""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from mosaic.cli import main


class JsonCommands(unittest.TestCase):
    def call(self, args, status):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            if status:
                with self.assertRaises(SystemExit) as raised:
                    main([*args, "--json"])
                self.assertEqual(raised.exception.code, status)
            else:
                main([*args, "--json"])
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        data = json.loads(out.getvalue())
        json.dumps(data, allow_nan=False)
        self.assertEqual(set(data), {"schema", "command", "ok", "result", "error"})
        self.assertEqual(data["schema"], "mosaic.cli/1")
        self.assertEqual(data["command"], " ".join(args[: 2 if args[0] == "models" else 1]))
        self.assertIs(data["ok"], status == 0)
        if status:
            self.assertIsNone(data["result"])
            self.assertTrue(all(data["error"][key] for key in ("code", "message", "hint")))
        else:
            self.assertIsNone(data["error"])
        return data

    def test_argument_errors_and_help(self):
        for cmd in ("models list", "models info", "plan", "build", "bands", "phonons"):
            with self.subTest(cmd=cmd):
                error = self.call([*cmd.split(), "--unknown"], 2)["error"]
                plural = cmd in ("bands", "phonons")
                self.assertEqual(
                    error["code"], "invalid_arguments" if plural else "invalid_argument"
                )
                self.assertTrue(self.call([*cmd.split(), "--help"], 0)["result"]["help"])

    def test_nonfinite_and_backend_failure(self):
        args = ["phonons", "input.npz", "--q", "0", "0", "0"]
        with patch("mosaic.cli._run", return_value={"frequency": float("inf")}):
            self.assertEqual(self.call(args, 2)["error"]["code"], "invalid_arguments")
        with patch("mosaic.cli._run", side_effect=RuntimeError("solver failed")):
            self.assertEqual(self.call(args, 2)["error"]["code"], "calculation_failed")

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires POSIX libc")
    def test_native_buffering_and_utf8_pipe(self):
        script = """
import ctypes
import os
import mosaic.cli as cli
def noisy(args):
    print("python diagnostic")
    os.write(1, b"fd diagnostic\\n")
    ctypes.CDLL(None).printf(b"buffered diagnostic")
    return {"label": "Γ"}
cli._run = noisy
cli.main(["models", "list", "--json"])
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=dict(os.environ, PYTHONIOENCODING="latin-1"),
            capture_output=True,
            check=True,
        )
        data = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(data["result"], {"label": "Γ"})
        for marker in (b"python diagnostic", b"fd diagnostic", b"buffered diagnostic"):
            self.assertIn(marker, proc.stderr)
