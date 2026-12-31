"""Offline 1.x checks for the public surface and signed modes."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

import mosaic


class Interface(unittest.TestCase):
    def test_exports_and_cli(self):
        exports = {
            "BACKENDS",
            "Backend",
            "Crystal",
            "IFCs",
            "calculate",
            "convert_model",
            "device_info",
            "execution_summary",
            "from_ase",
            "identify",
            "load_backend",
            "mesh",
            "path",
            "plan",
            "validate",
        }
        self.assertTrue(exports.issubset(mosaic.__all__))
        self.assertTrue(all(hasattr(mosaic, key) for key in exports))
        cli = [sys.executable, "-m", "mosaic"]
        self.assertEqual(
            subprocess.check_output(cli + ["--version"], text=True).strip(), mosaic.__version__
        )
        archive = Path(__file__).with_name("la.legacy.npz")
        for points, code in [(["0", ".375", ".3125"], 0), (["0"], 2)]:
            result = subprocess.run(
                cli + ["phonons", str(archive), "--json", "--q", *points],
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(result.returncode, code, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual((data["schema"], data["command"]), ("mosaic.cli/1", "phonons"))
            self.assertIs(data["ok"], code == 0)
            self.assertIsNone(data["error" if code == 0 else "result"])
            if code:
                self.assertTrue({"code", "message", "hint"}.issubset(data["error"]))
            else:
                self.assertEqual(data["result"]["execution"]["selected_device"], "cpu")

    def test_soft_optical_modes_keep_both_signs(self):
        # Three exact translations and three optical modes, two below 2 MHz.
        c = mosaic.Crystal(np.eye(3), [[0, 0, 0], [0.5, 0, 0]], [1, 1], [1, 1])
        springs = np.diag([-1.0e-12, 2.25e-12, 1.0]) / (2 * 15.633302**2)
        h = np.kron([[1, -1], [-1, 1]], springs)
        fc = mosaic.IFCs(c, [[0, 0, 0]], h[None])
        for gauge in ("cell", "position"):
            nu = fc.frequencies([[0, 0, 0], [1e-9, 0, 0]], gauge=gauge)
            self.assertTrue(np.all(nu[:, 0] < 0))
            self.assertTrue(np.all(nu[:, -2] > 0))
            np.testing.assert_allclose(nu[:, [0, -2]], [[-1e-6, 1.5e-6]] * 2, rtol=0, atol=1e-9)
