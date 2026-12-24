"""Fresh fits, CLI model selection and stringent native derivative checks."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import IFCs, calculate, load_backend, validate
from mosaic.cli import main


def _cli(*args):
    with redirect_stdout(io.StringIO()) as stream:
        main([str(x) for x in args])
    return json.loads(stream.getvalue())


class ModelOptions(unittest.TestCase):
    def test_bad_cli_selection(self):
        for args in (
            ["describe", "--backend", "tace", "--trust-checkpoint"],
            ["build", "input", "output", "--backend", "tace", "--trust-checkpoint"],
            ["validate", "input", "--backend", "mace", "--modal", "PBE"],
            ["plan", "input", "--backend", "nequip", "--head", "B"],
            ["plan", "input", "--backend", "nequip", "--species-map", "[]"],
            ["plan", "input", "--backend", "sevennet", "--model-key", "a"],
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                main(args)
            self.assertEqual(err.exception.code, 2)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("ase"),
        "requires local extra",
    )
    def test_reference_planning(self):
        from mosaic.validation import _reference_plan

        # A skew candidate box, translated far outside the input cell.
        labels = {(0, 1): [(20 + i, 31 + j, -40) for i in range(-2, 3) for j in range(6)]}
        self.assertEqual(_reference_plan(labels, 2, "auto", None)[:2], ("direct", (5, 6, 1)))
        self.assertEqual(_reference_plan(labels, 10, "auto", None)[:2], ("skew", (7, 7, 7)))
        self.assertEqual(_reference_plan(labels, 2, "direct", (5, 6, 1))[1], (5, 6, 1))
        with self.assertRaisesRegex(ValueError, "alias"):
            _reference_plan(labels, 2, "direct", (5, 5, 1))
        for repeats in ((1, -2, 1), (1.0, 3.0, 1.0), (2, 2)):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                _reference_plan(labels, 2, "direct", repeats)
        with self.assertRaisesRegex(ValueError, "direct"):
            _reference_plan(labels, 2, "skew", (5, 6, 1))


class CustomFits(unittest.TestCase):
    def _check(self, name):
        import torch

        from validation.fit_custom import FACTORIES, SPECIES, run

        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "new"
            previous = torch.get_default_dtype()
            result = run(name, dest)
            self.assertEqual(previous, torch.get_default_dtype())
            losses = result["training_mse_eV2"]
            self.assertLess(losses[-1], losses[0])
            self.assertLess(result["max_abs"]["image_blocks_eV_A2"], 1e-10)
            self.assertLess(result["live_model"]["max_abs"]["image_blocks_eV_A2"], 1e-10)
            self.assertGreater(result["reversed_phase_error_eV_A2"], 1e-4)
            archive = dest / f"custom-{name}.ifc.npz"
            frame = dest / "heldout.extxyz"
            ckpt = dest / ("fit" + FACTORIES[name][1])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_backend(name, ckpt)
            options = {"species_map": SPECIES} if name == "nequip" else {}
            args = ["--backend", name, "--checkpoint", ckpt, "--trust-checkpoint"]
            if name == "nequip":
                with self.assertRaisesRegex(ValueError, "species_map"):
                    load_backend(name, ckpt, trust_checkpoint=True)
                with self.assertRaisesRegex(ValueError, "model_key"):
                    load_backend(name, ckpt, trust_checkpoint=True, model_key="absent")
                args += ["--species-map", json.dumps(SPECIES), "--model-key", "sole_model"]
            if name == "sevennet":
                with self.assertRaisesRegex(ValueError, "modal"):
                    load_backend(name, ckpt, trust_checkpoint=True, modal="PBE")
                # The upstream conversion starts from initialized parameters.
                # It must never silently replace a missing learned tensor.
                incomplete = torch.load(ckpt, map_location="cpu", weights_only=False)
                incomplete["config"]["use_flash_tp"] = True
                del incomplete["model_state_dict"]["edge_embedding.basis_function.coeffs"]
                damaged = dest / "incomplete.pth"
                torch.save(incomplete, damaged)
                with self.assertRaisesRegex(ValueError, "did not preserve parameter"):
                    load_backend(name, damaged, trust_checkpoint=True)
            description = _cli("describe", *args)
            self.assertEqual(description["atomic_numbers"], [6, 14])
            self.assertEqual(description["sha256"], result["metadata"]["sha256"])
            self.assertEqual(description["sha256_kind"], "file")
            self.assertEqual(description["type_indices"]["6"], int(name == "sevennet"))
            self.assertEqual(description["layers"], 3 if name == "nequip" else 2)
            self.assertEqual(description["cutoff_A"], 2.65)
            if name == "nequip":
                self.assertLess(result["package"]["max_abs"]["image_blocks_eV_A2"], 1e-10)
                self.assertEqual(description["species_map"], SPECIES)
                for file in (ckpt, dest / "fit.nequip.zip"):
                    for engine in ("auto", "graph"):
                        inferred = load_backend(file, trust_checkpoint=True, engine=engine)
                        self.assertEqual(
                            inferred.describe()["species_map_source"], "training transform"
                        )
                        self.assertEqual(inferred.species_map, SPECIES)
                self.assertEqual(
                    description["per_edge_type_cutoff"]["siliconSite"]["carbonSite"], 1.96
                )
            with patch(
                "mosaic._trained.TrainedBackend.build",
                side_effect=AssertionError("unexpected build"),
            ):
                forecast = _cli("validate", frame, *args, "--plan-only", "--method", "skew")
                self.assertEqual(forecast["candidates"], result["blocks"])
                report = _cli("validate", archive, *args, "--method", "skew")
                self.assertEqual(report["native_supercells"], 31)
                self.assertLess(report["max_abs"]["all_plane_sums_eV_A2"], 1e-10)
                self.assertTrue(report["passed"])
            fc = IFCs.load(archive)
            model = load_backend(name, ckpt, trust_checkpoint=True, **options)
            if name == "sevennet":
                raw = torch.load(ckpt, map_location="cpu", weights_only=False)
                config = raw["config"]
                config["_type_map"] = {str(k): v for k, v in config["_type_map"].items()}
                weights = dest / "weights"
                torch.save({"module." + k: v for k, v in raw["model_state_dict"].items()}, weights)
                exported = load_backend(weights, trust_checkpoint=True, config=config)
                np.testing.assert_allclose(
                    calculate(fc.crystal, exported).B, fc.B, atol=1e-11, rtol=0
                )
            with self.assertRaisesRegex(ValueError, "alias"):
                validate(fc.crystal, model, repeats=(1, 1, 1))
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                validate(fc, model, save=archive)
            with self.assertRaisesRegex(ValueError, "sha256"):
                validate(replace(fc, metadata={**fc.metadata, "sha256": "0" * 64}), model)
            # Reversing every image keeps reciprocity, the sum rule and the
            # entire Gamma Hessian. Independent image rows must still reject it.
            bad = replace(fc, B=fc.B[::-1])
            np.testing.assert_allclose(fc.hessian([0, 0, 0]), bad.hessian([0, 0, 0]), atol=1e-12)
            new = dest / "checked.npz"
            with self.assertRaisesRegex(ValueError, "validation failed|spurious"):
                validate(bad, model, save=new)
            self.assertFalse(new.exists())
            validation = _cli("validate", frame, *args, "--save", new)
            self.assertTrue(validation["passed"])
            checked = IFCs.load(new)
            np.testing.assert_array_equal(fc.R, checked.R)
            np.testing.assert_allclose(fc.B, checked.B, atol=1e-12, rtol=0)
            self.assertEqual(previous, torch.get_default_dtype())
            self._empty_receivers(model)
            # Re-read the new fit without the backend name or a meaningful
            # extension. Check the saved portable model on the held-out cell.
            unknown = dest / "unnamed"
            unknown.write_bytes(ckpt.read_bytes())
            portable = dest / "portable"
            report = _cli(
                "convert-model",
                portable,
                "--checkpoint",
                unknown,
                "--sha256",
                description["sha256"],
                "--check",
                frame,
                *(["--species-map", json.dumps(SPECIES)] if name == "nequip" else []),
            )
            self.assertLess(max(report["max_abs"].values()), 1e-10)
            self.assertLess(max(report["ifc_max_abs"].values()), 1e-10)
            reloaded = load_backend(portable, sha256=report["sha256"])
            self.assertEqual(reloaded.describe()["origin"]["sha256"], description["sha256"])
            np.testing.assert_allclose(calculate(fc.crystal, reloaded).B, fc.B, atol=1e-11, rtol=0)
            self.assertTrue(validate(fc.crystal, reloaded)["passed"])
            if name == "nequip":
                from copy import deepcopy

                from nequip.model.inference_models.torchscript import save_torchscript_model

                script = dest / "unfrozen.nequip.pth"
                save_torchscript_model(
                    deepcopy(model.model), model.model.metadata, str(script), "cpu"
                )
                scripted = load_backend(script, trust_checkpoint=True, **options)
                self.assertEqual(scripted.describe()["checkpoint_format"], "nequip-torchscript")
                np.testing.assert_allclose(
                    calculate(fc.crystal, scripted).B, fc.B, atol=1e-11, rtol=0
                )
            self._live(name, model.model, fc, options)

    def _empty_receivers(self, model):
        from ase import Atoms

        # The first carbon sees two Si images. With the ordered NequIP
        # cutoffs Si receives no edges, but displacing it still costs energy.
        # The second carbon is fully isolated in all three models.
        atoms = Atoms(
            "SiCC", positions=[[0, 0, 0], [2.1, 0, 0], [1, 4, 4]], cell=[4.4, 9, 9], pbc=True
        )
        fc = calculate(atoms, model)
        self.assertEqual(fc.metadata["plan"]["edges"], 2 if model.name == "nequip" else 4)
        self.assertGreater(abs(fc.B[:, :3]).max(), 1e-3)
        np.testing.assert_array_equal(fc.B[:, -3:], 0)
        np.testing.assert_array_equal(fc.B[:, :, -3:], 0)
        self.assertLess(validate(fc, model)["max_abs"]["image_blocks_eV_A2"], 1e-10)

        # With no edges at all, keep the model's atomic energies and the
        # origin slab of exact zeros so the ordinary solver can still run.
        atoms = Atoms("SiC", positions=[[0, 0, 0], [3.1, 0, 0]], cell=[8] * 3, pbc=True)
        fc = calculate(atoms, model)
        self.assertEqual(fc.metadata["plan"]["edges"], 0)
        np.testing.assert_array_equal(fc.R, [[0, 0, 0]])
        np.testing.assert_array_equal(fc.B, 0)
        np.testing.assert_array_equal(fc.forces, 0)
        self.assertEqual(validate(fc, model)["blocks"], 0)

    def _live(self, name, source, fc, options):
        import torch

        with self.assertRaises(ValueError):
            load_backend(name, model=torch.nn.Linear(2, 1))
        source.train().float().requires_grad_(True)
        if name == "mace":
            # Pre-multihead releases omit this optional attribute.
            del source.heads
        if name == "nequip":
            collection = torch.nn.ModuleDict({"chosen": source, "unused": source})
            with self.assertRaisesRegex(ValueError, "model_key"):
                load_backend(name, model=collection, **options)
            options = {**options, "model_key": "chosen"}
            native = collection
        else:
            native = source
        with self.assertRaisesRegex(ValueError, "only to files"):
            load_backend(name, model=native, trust_checkpoint=True)
        with self.assertRaisesRegex(ValueError, "either"):
            load_backend(name, "file", model=native)
        with self.assertRaisesRegex(ValueError, "pinned"):
            load_backend("tace", model=native)
        with self.assertRaisesRegex(TypeError, "PyTorch module"):
            load_backend(name, model=native.state_dict())
        param = next(source.parameters())
        saved = param.detach().clone()
        backend = load_backend(name, model=native, **options)
        self.assertTrue(source.training)
        self.assertTrue(param.requires_grad)
        self.assertEqual(param.dtype, torch.float32)
        self.assertFalse(backend.model.training)
        self.assertFalse(any(x.requires_grad for x in backend.model.parameters()))
        self.assertTrue(all(x.dtype == torch.float64 for x in backend.model.parameters()))
        torch.testing.assert_close(param, saved, rtol=0, atol=0)
        self.assertEqual(backend.describe()["sha256_kind"], "state_dict")
        old = next(backend.model.parameters()).detach().clone()
        with torch.no_grad():
            param.add_(0.5)
        torch.testing.assert_close(next(backend.model.parameters()), old, rtol=0, atol=0)
        self.assertNotEqual(backend.sha256, load_backend(name, model=native, **options).sha256)
        with self.assertRaisesRegex(ValueError, "digest"):
            validate(fc, backend)
        self.assertTrue(validate(fc.crystal, backend, method="direct")["passed"])
        with torch.no_grad():
            param.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            load_backend(name, model=native, **options)

    @unittest.skipUnless(importlib.util.find_spec("mace"), "requires the MACE extra")
    def test_mace(self):
        self._check("mace")

    @unittest.skipUnless(importlib.util.find_spec("nequip"), "requires the NequIP extra")
    def test_nequip(self):
        self._check("nequip")

    @unittest.skipUnless(importlib.util.find_spec("sevenn"), "requires the SevenNet extra")
    def test_sevennet(self):
        self._check("sevennet")
