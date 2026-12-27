"""Native module tests with generated weights and opt-in published checkpoints."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaic import Crystal, IFCs, calculate, load_backend, plan
from mosaic.cli import main

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("mace"), "requires the MACE extra")
class MaceLayers(unittest.TestCase):
    def test_density_dispatch_and_signed_cover(self):
        import torch
        from ase import Atoms

        from mosaic._accelerate import Unsupported
        from mosaic._trained import default_dtype
        from mosaic.checkpoints import OMAT_MEDIUM
        from mosaic.incremental import IFCCache
        from validation.compare_release import check
        from validation.fit_custom import _mace

        atoms = Atoms("SiC", positions=[[0, 0, 0], [1.75, 0, 0]], cell=[4, 7, 7], pbc=True)
        with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
            torch.manual_seed(313)
            native = _mace(density=True, correlation=3)[0]
            native.heads = ["custom"]
            attention = _mace()[0]
        fit = load_backend(model=native)
        self.assertEqual(plan(atoms, fit)["engine"], "omat")
        self.assertEqual(
            plan(atoms, load_backend("mace", model=native, mace_fast=True))["engine"], "omat"
        )
        reference = calculate(atoms, model=native, engine="projected")
        check(reference, calculate(atoms, fit), extended=True)
        check(reference, calculate(atoms, model=native, acceleration="rows"), extended=True)
        cache = IFCCache(fit, strict=True)
        check(reference, cache.calculate(atoms))
        self.assertEqual(cache.storage()["jet_bytes"], cache.last["jets_bound"])

        # Authoritative-looking provenance must never admit the wrong operators.
        other = load_backend(model=attention)
        other.sha256, other.digest_kind = OMAT_MEDIUM, "file"
        self.assertNotIn(plan(atoms, other)["engine"], ("omat", "product"))
        with self.assertRaisesRegex(ValueError, "layout"):
            IFCCache(other, strict=True)
        doubled = atoms.repeat((2, 1, 1))
        self.assertEqual(plan(doubled, other)["engine"], "cover")
        check(
            calculate(doubled, model=attention, engine="projected"),
            calculate(doubled, model=attention),
        )

        # Corrupt a real angular coefficient while preserving its shape.
        # The product can use the actual tensor, but symmetry is no longer proven.
        coupling = native.products[0].symmetric_contractions.contractions[0].U_matrix_2
        coupling[0, 1, 0] += 0.125
        altered = load_backend(model=native, acceleration="rows")
        with self.assertRaisesRegex(Unsupported, "sign action"):
            plan(atoms, altered)

    def test_custom_plain_and_multihead(self):
        """Extra architectures exercise depth, residuals and readout placement."""
        import torch
        from ase import Atoms
        from mace import modules
        from mace.tools.torch_tools import default_dtype

        # e3nn 0.4.4 needs MACE's load configuration for its bundled constants.
        from e3nn import o3  # isort: skip

        from mosaic._comparison import compare
        from mosaic._native import labels
        from validation.reference import direct

        atoms = Atoms(
            "CO", positions=[[0.0, 0.0, 0.0], [1.23, 0.23, -0.12]], cell=[2.7, 8.0, 8.0], pbc=True
        )
        with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
            torch.manual_seed(1917)
            for depth, cls in ((1, modules.MACE), (3, modules.ScaleShiftMACE)):
                kwargs = {}
                if depth == 3:
                    kwargs.update(
                        atomic_inter_shift=[0.03, 0.2],
                        atomic_inter_scale=[1.5, 0.6],
                        use_last_readout_only=True,
                    )
                net = (
                    cls(
                        r_max=1.8,
                        num_bessel=3,
                        num_polynomial_cutoff=5,
                        max_ell=1,
                        interaction_cls=modules.RealAgnosticResidualInteractionBlock,
                        interaction_cls_first=modules.RealAgnosticInteractionBlock,
                        num_interactions=depth,
                        num_elements=2,
                        hidden_irreps=o3.Irreps("3x0e + 3x1o"),
                        MLP_irreps=o3.Irreps("4x0e"),
                        atomic_energies=np.array([[0.1, -0.2], [0.3, -0.4]]),
                        avg_num_neighbors=2.0,
                        atomic_numbers=[6, 8],
                        correlation=2,
                        gate=torch.nn.functional.silu,
                        radial_MLP=[4, 4],
                        heads=["a", "b"],
                        **kwargs,
                    )
                    .eval()
                    .requires_grad_(False)
                )
                repeats = (2 * depth + 1, 1, 1)
                with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "test.model"
                    torch.save(net, path)
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    with self.assertRaisesRegex(ValueError, "head"):
                        load_backend("mace", path, sha256=digest)
                    # Compare the historical mace_fast fallback to its exact projected baseline.
                    fc = calculate(
                        atoms,
                        "mace",
                        checkpoint=path,
                        sha256=digest,
                        head="a",
                        tile=1,
                        engine="projected",
                    )
                    automatic = calculate(
                        atoms, "mace", checkpoint=path, sha256=digest, head="a", tile=1
                    )
                    self.assertEqual(automatic.metadata["engine_requested"], "auto")
                    np.testing.assert_array_equal(automatic.R, fc.R)
                    np.testing.assert_allclose(automatic.B, fc.B, rtol=0, atol=1e-10)
                    self.assertNotIn("mace_engine", fc.metadata)
                    for source in ({"checkpoint": path, "sha256": digest}, {"model": net}):
                        fallback = calculate(
                            atoms, "mace", **source, head="a", tile=1, mace_fast=True
                        )
                        self.assertEqual(fallback.metadata["mace_engine"], "generic")
                        self.assertIn("layout", fallback.metadata["mace_fallback"])
                        np.testing.assert_array_equal(fallback.R, fc.R)
                        np.testing.assert_array_equal(fallback.B, fc.B)
                        np.testing.assert_array_equal(fallback.forces, fc.forces)
                    ref = direct("mace", net, atoms, repeats)
                    table = labels(atoms, 1.8, depth, repeats)
                    result = compare(fc, repeats, ref, table)
                    self.assertLess(max(result["max_abs"].values()), 1e-10)
                    other = calculate(atoms, "mace", checkpoint=path, sha256=digest, head="b")
                    ref_b = direct("mace", net, atoms, repeats, head="b")
                    self.assertLess(
                        max(compare(other, repeats, ref_b, table)["max_abs"].values()), 1e-10
                    )
                    self.assertGreater(
                        abs(fc.metadata["energy_eV"] - other.metadata["energy_eV"]), 1e-6
                    )


class Published(unittest.TestCase):
    def _test_build(self, name):
        import torch
        from ase.io import read

        from validation.check_models import check

        source = ROOT / "examples/la.extxyz"
        atoms = read(source)
        archive = ROOT / f"examples/la.{name}.ifc.npz"
        if name == "nequip":
            from validation.reference import NEQUIP

            with Path(os.environ["NEQUIP_CHECKPOINT"]).expanduser().open("rb") as stream:
                cutoff, depth = NEQUIP[hashlib.file_digest(stream, "sha256").hexdigest()]
            if depth != 6:
                size = {2: "s", 4: "m"}[depth]
                archive = ROOT / f"validation/results/nequip-{size}-la.ifc.npz"
        expected = IFCs.load(archive)
        original = torch.get_default_dtype()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "model.npz"
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                main(["build", str(source), str(out), "--backend", name, "--tile", "3"])
            self.assertEqual(json.loads(stream.getvalue())["metadata"]["backend"], f"mosaic.{name}")
            actual = IFCs.load(out)
            np.testing.assert_array_equal(actual.R, expected.R)
            np.testing.assert_allclose(actual.B, expected.B, rtol=0, atol=1e-10)
            self.assertNotIn("row_batch", actual.metadata)
            if name != "tace":
                fast = Path(directory) / "batched.npz"
                with contextlib.redirect_stdout(io.StringIO()):
                    main(
                        [
                            "build",
                            str(source),
                            str(fast),
                            "--backend",
                            name,
                            "--tile",
                            "5",
                            "--row-batch",
                            "3",
                        ]
                    )
                batched = IFCs.load(fast)
                self.assertEqual(batched.metadata["row_batch"], 3)
                self.assertEqual(batched.metadata["row_engine"], "vmap")
                np.testing.assert_array_equal(batched.R, actual.R)
                np.testing.assert_allclose(batched.B, actual.B, rtol=0, atol=1e-10)
                np.testing.assert_allclose(batched.forces, actual.forces, rtol=0, atol=1e-10)
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                main(["plan", str(source), "--backend", name])
            self.assertEqual(
                json.loads(stream.getvalue())["reached"], actual.metadata["plan"]["reached"]
            )
        self.assertEqual(original, torch.get_default_dtype())
        if name in ("mace", "nequip", "sevennet"):
            backend = load_backend(name)
            if name == "mace":
                cutoff, depth = 6.0, 2
            elif name == "sevennet":
                cutoff, depth = 5.0, 5
            else:
                self.assertEqual(actual.metadata["pair_repulsion"], "ZBL")
                self.assertEqual(actual.metadata["layers"], depth)
                self.assertEqual(actual.metadata["cutoff_A"], cutoff)
            self.assertEqual(
                plan(atoms, backend)["reached"], [4 + 16 * k for k in range(depth + 1)]
            )
            atoms.numbers[0] = 118
            with self.assertRaisesRegex(ValueError, "element"):
                calculate(atoms, backend)
            with self.assertRaisesRegex(ValueError, "cutoff"):
                calculate(
                    Crystal(np.diag([cutoff, 8.0, 8.0]), [[0.0, 0.0, 0.0]], [6], [12.0]), backend
                )
            del backend
        else:
            self.assertEqual(actual.metadata["updated_buffers"], 0)
        # Full native total energy, independent of both the build and saved file.
        result = check(name, os.environ[name.upper() + "_CHECKPOINT"], "chain")
        self.assertLess(result["max_abs"]["image_blocks_eV_A2"], 1e-8)

    @unittest.skipUnless(os.environ.get("MOSAIC_TEST_MACE") == "1", "opt in to MACE-OMAT")
    def test_mace(self):
        self._test_build("mace")

    @unittest.skipUnless(os.environ.get("MOSAIC_TEST_TACE") == "1", "opt in to TACE-OAM")
    def test_tace(self):
        self._test_build("tace")

    @unittest.skipUnless(os.environ.get("MOSAIC_TEST_NEQUIP") == "1", "opt in to NequIP-OAM")
    def test_nequip(self):
        self._test_build("nequip")

    @unittest.skipUnless(os.environ.get("MOSAIC_TEST_SEVENNET") == "1", "opt in to SevenNet-0")
    def test_sevennet(self):
        self._test_build("sevennet")
