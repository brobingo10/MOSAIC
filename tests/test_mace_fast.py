"""Production dispatch, product curvature, fallback and CLI coverage."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import IFCs, calculate, load_backend
from mosaic.cli import main

ROOT = Path(__file__).resolve().parents[1]


class FastOptions(unittest.TestCase):
    def test_mace_only(self):
        for name in ("tace", "sevennet", "nequip"):
            with self.assertRaisesRegex(ValueError, "mace_fast"):
                load_backend(name, mace_fast=True)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            main(["build", "unused", "unused.npz", "--backend", "sevennet", "--mace-fast"])
        self.assertIn("--mace-fast requires --backend mace", err.getvalue())


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class Product(unittest.TestCase):
    def test_boolean_only(self):
        for opt in (None, "auto", 1):
            with self.assertRaisesRegex(ValueError, "mace_fast"):
                load_backend("mace", "unused", mace_fast=opt)

    def test_asymmetric_cubic(self):
        from types import SimpleNamespace

        import torch

        from mosaic._omat import Factored

        # Asymmetric angular slots make missing permutations observable.
        rng = torch.Generator().manual_seed(89)

        def sample(*dims):
            return torch.randn(*dims, generator=rng, dtype=torch.float64)

        w = [sample(2, 2, 3) for _ in range(3)]
        u = [sample(1, *([2] * i), 2) for i in (1, 2, 3)]
        op = SimpleNamespace(
            correlation=3, weights=[w[1], w[0]], weights_max=w[2], U_tensors=lambda k: u[k - 1]
        )
        x = sample(2, 3, 2)
        val, jac, half = Factored(op).coefficients(x, torch.eye(2, dtype=x.dtype))
        for index, point in enumerate(x.flatten(0, 1)):
            species, channel = divmod(index, 3)
            a, b, c = [t[0] @ wt[species, :, channel] for t, wt in zip(u, w, strict=True)]

            def value(z, a=a, b=b, c=c):
                return a @ z + z @ b @ z + torch.einsum("ijk,i,j,k->", c, z, z, z)

            ad = torch.autograd.functional
            for got, ref in (
                (val[index, 0, 0], value(point)),
                (jac[index, 0], ad.jacobian(value, point)),
                (2 * half[index], ad.hessian(value, point)),
            ):
                torch.testing.assert_close(got, ref, atol=1e-12, rtol=0)


@unittest.skipUnless(os.environ.get("MOSAIC_TEST_MACE") == "1", "opt in to MACE-OMAT")
class FastMACE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ase.io import read

        cls.atoms = read(ROOT / "examples/la.extxyz")
        cls.model = load_backend("mace", tile=3, mace_fast=True, row_batch=2)

    def test_cli_and_partial_tiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out.npz"
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                main(
                    [
                        "build",
                        str(ROOT / "examples/la.extxyz"),
                        str(target),
                        "--backend",
                        "mace",
                        "--tile",
                        "3",
                        "--mace-fast",
                    ]
                )
            self.assertEqual(json.loads(stream.getvalue())["metadata"]["mace_engine"], "omat")
            saved = IFCs.load(target)
            old = IFCs.load(ROOT / "mosaic/data/la.mace.ifc.npz")
            np.testing.assert_array_equal(saved.R, old.R)
            np.testing.assert_allclose(saved.B, old.B, rtol=0, atol=1e-10)
            self.assertEqual(
                {k[:3] for k in saved.iter_blocks()}, {k[:3] for k in old.iter_blocks()}
            )

    def test_empty_and_hook_fallback_then_reuse(self):
        from ase import Atoms

        empty = Atoms("Cu", cell=[14, 14, 14], pbc=True)
        fallback = calculate(empty, self.model)
        expected = calculate(empty, "mace", row_batch=2, tile=3)
        self.assertIn("empty", fallback.metadata["mace_fallback"])
        np.testing.assert_array_equal(fallback.B, expected.B)
        np.testing.assert_array_equal(fallback.forces, expected.forces)
        self.assertEqual(fallback.metadata["energy_eV"], expected.metadata["energy_eV"])
        with self.model.model.readouts[0].register_forward_hook(lambda *args: None):
            hooked = calculate(self.atoms, self.model)
        self.assertEqual(hooked.metadata["mace_engine"], "generic")
        self.assertEqual(hooked.metadata["row_batch"], 2)
        self.assertIn("instrumented", hooked.metadata["mace_fallback"])
        for _ in range(2):
            fc = calculate(self.atoms, self.model)
            self.assertEqual(fc.metadata["mace_engine"], "omat")
            self.assertNotIn("row_batch", fc.metadata)
            np.testing.assert_array_equal(fc.R, hooked.R)
            np.testing.assert_allclose(fc.B, hooked.B, rtol=0, atol=1e-10)

    def test_no_silent_retry(self):
        with (
            patch("mosaic._omat.build", side_effect=ArithmeticError("curvature")),
            self.assertRaisesRegex(ArithmeticError, "curvature"),
        ):
            calculate(self.atoms, self.model)
        with self.assertRaisesRegex(ValueError, "head"):
            load_backend("mace", head="invalid", mace_fast=True)
