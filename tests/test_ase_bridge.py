"""Live ASE calculators, each run in its own optional dependency profile."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import mosaic
from mosaic.ase_bridge import backend_from_calculator, inspect_calculator

Q = [0.173, -0.397, 0.263]


def installed(*names):
    return all(importlib.util.find_spec(name) for name in ("torch", "ase", "matscipy", *names))


def crystal(a=3.95, x=1.75):
    from ase import Atoms
    from ase.constraints import FixAtoms

    return Atoms(
        "SiC",
        positions=[[0, 0, 0], [x, 0.21, 0.16]],
        masses=[29.0, 13.0],
        cell=[a, 11.0, 12.0],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
        info={"label": "original"},
    )


class Interface(unittest.TestCase):
    def test_saved_ifcs_without_extras(self):
        missing = dict.fromkeys(("torch", "ase", "mace", "nequip", "sevenn", "chgnet"))
        example = Path(mosaic.__file__).parent / "data" / "la.mace.ifc.npz"
        with patch.dict(sys.modules, missing):
            self.assertTrue(callable(mosaic.from_ase))
            self.assertEqual(mosaic.IFCs.load(example).frequencies(Q).shape, (12,))
            self.assertFalse(inspect_calculator(None)["supported"])

    def test_same_name_and_opaque_forces(self):
        class MACECalculator:
            __module__ = "mace.calculators.mace"
            model_path = "must-never-be-opened"

            @property
            def model(self):
                raise AssertionError("inspected an unknown calculator")

            def get_forces(self):
                raise AssertionError("called ASE")

        calc = MACECalculator()
        report = inspect_calculator(calc)
        self.assertIsNone(report["family"])
        self.assertFalse(report["supported"])
        self.assertIn("original", report["reason"])
        with self.assertRaisesRegex(ValueError, "unsupported ASE"):
            backend_from_calculator(calc)

    @unittest.skipUnless(importlib.util.find_spec("ase"), "requires ASE")
    def test_geometry_and_missing_calculator(self):
        atoms = crystal()
        self.assertEqual(len(mosaic.Crystal.from_ase(atoms)), 2)
        with self.assertRaisesRegex(ValueError, "atoms.calc"):
            mosaic.from_ase(atoms)
        atoms.pbc[0] = False
        with self.assertRaisesRegex(ValueError, "periodicity"):
            mosaic.from_ase(atoms, calculator=object())
        with self.assertRaisesRegex(TypeError, "ASE Atoms"):
            mosaic.from_ase("file.xyz")


def raw(atoms, calculator):
    # Force an actual calculator evaluation on another structure object.
    other = atoms.copy()
    other.calc = calculator
    calculator.reset()
    energy = other.get_potential_energy(apply_constraint=False)
    forces = other.get_forces(apply_constraint=False)
    return energy, forces


def state(model):
    """Include identities, counters, gradients and non-persistent buffers."""
    layers = [(id(m), m.training) for m in model.modules()]
    tensors = {}
    for key, t in [*model.named_parameters(), *model.named_buffers()]:
        tensors[key] = (id(t), t.data_ptr(), t._version, t.requires_grad, t.detach().clone())
        if t.is_leaf and t.grad is not None:
            g = t.grad
            tensors[key + ".grad"] = (id(g), g.data_ptr(), g._version, g.requires_grad, g.clone())
    return layers, tensors


class Live(unittest.TestCase):
    def same_ifcs(self, actual, reference):
        from mosaic._comparison import blocks

        a, b = blocks(actual), blocks(reference)
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(any(r[0] < 0 for i, j, r in a))
        np.testing.assert_array_equal(actual.R, reference.R)
        for key, block in a.items():
            np.testing.assert_allclose(block, b[key], atol=2e-11, rtol=0)
        self.assertGreater(abs(reference.hessian(Q).imag).max(), 1e-10)
        for method in ("hessian", "dynamical_matrix", "frequencies"):
            np.testing.assert_allclose(
                getattr(actual, method)(Q), getattr(reference, method)(Q), atol=2e-10, rtol=0
            )
        np.testing.assert_allclose(actual.forces, reference.forces, atol=2e-11, rtol=0)
        self.assertAlmostEqual(actual.metadata["energy_eV"], reference.metadata["energy_eV"], 10)

    def exercise(self, family, atoms, calc, model, selection, *, promoted, tol):
        import torch

        from mosaic._weights import _state_digest

        atoms.calc = calc
        energy, forces = raw(atoms, calc)
        self.assertGreater(abs(forces[0]).max(), tol)
        np.testing.assert_array_equal(atoms.get_forces()[0], np.zeros(3))
        # Mimic a researcher with a pending optimizer step.
        param = next(p for p in model.parameters() if p.numel())
        param.requires_grad_(True)
        param.grad = torch.full_like(param, 0.125)
        digest = _state_digest(model)
        reference = mosaic.load_backend(family, model=model, **selection)
        native = mosaic.calculate(atoms, reference)
        before = atoms.copy()
        constraint = atoms.constraints[0]
        dtype = torch.get_default_dtype()

        def check_call(action):
            layers, tensors = state(model)
            results, cached = calc.results, calc.atoms
            saved, ids = deepcopy(results), {k: id(v) for k, v in results.items()}
            with patch.object(type(calc), "calculate", side_effect=AssertionError("called ASE")):
                action()
            self.assertEqual(torch.get_default_dtype(), dtype)
            self.assertIs(atoms.calc, calc)
            self.assertIs(atoms.constraints[0], constraint)
            np.testing.assert_array_equal(constraint.index, [0])
            self.assertEqual(atoms.info, before.info)
            self.assertEqual(atoms.arrays.keys(), before.arrays.keys())
            for key, value in atoms.arrays.items():
                np.testing.assert_array_equal(value, before.arrays[key])
            np.testing.assert_array_equal(atoms.pbc, before.pbc)
            np.testing.assert_array_equal(atoms.cell, before.cell)
            self.assertIs(calc.atoms, cached)
            self.assertIs(calc.results, results)
            self.assertEqual({k: id(v) for k, v in results.items()}, ids)
            for key, value in results.items():
                np.testing.assert_array_equal(value, saved[key])
            after, current = state(model)
            self.assertEqual(layers, after)
            self.assertEqual(tensors.keys(), current.keys())
            for key, value in tensors.items():
                self.assertEqual(value[:-1], current[key][:-1])
                torch.testing.assert_close(value[-1], current[key][-1], atol=0, rtol=0)
            again, force = raw(atoms, calc)
            self.assertAlmostEqual(again, energy, 6)
            np.testing.assert_allclose(force, forces, atol=tol, rtol=0)

        def success():
            report = inspect_calculator(calc)
            self.assertTrue(report["supported"], report["reason"])
            self.assertEqual(report["family"], family)
            self.assertEqual(report["calculator"]["selection"], selection)
            self.assertIn("engine", report["options"])
            json.dumps(report, allow_nan=False)

            backend = backend_from_calculator(calc)
            self.assertIsNot(backend.model, model)
            self.assertNotEqual(next(backend.model.parameters()).data_ptr(), param.data_ptr())
            plan = mosaic.plan(atoms, backend)
            actual = mosaic.from_ase(atoms)
            self.same_ifcs(actual, native)
            self.assertAlmostEqual(actual.metadata["energy_eV"], energy, delta=tol)
            np.testing.assert_allclose(actual.forces, forces, atol=tol, rtol=0)
            self.assertEqual(actual.metadata["engine"], native.metadata["engine"])
            self.assertEqual(mosaic.execution_summary(plan), mosaic.execution_summary(actual))
            for key in ("masses", "positions", "cell", "numbers"):
                np.testing.assert_array_equal(
                    getattr(actual.crystal, key), getattr(native.crystal, key)
                )
            info = actual.metadata
            self.assertEqual(info["ase_calculator"], report["calculator"])
            self.assertEqual(info["ase_calculator"]["promoted_to_float64"], promoted)
            self.assertEqual(info["checkpoint_format"], "live")
            self.assertEqual(info["sha256_kind"], "state_dict")
            self.assertEqual(info["sha256"], digest)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "live.npz"
                actual.save(path)
                self.assertEqual(mosaic.IFCs.load(path).metadata, info)
            other = atoms.copy()
            other.positions[1, 2] += 0.076
            self.same_ifcs(mosaic.calculate(other, backend), mosaic.calculate(other, reference))

        def failure():
            boundary = atoms.copy()
            boundary.cell[0, 0] = reference.cutoff
            with self.assertRaisesRegex(ValueError, "cutoff"):
                mosaic.from_ase(boundary, calculator=calc)
            with self.assertRaisesRegex(ValueError, "tile"):
                mosaic.from_ase(atoms, tile=0)
            with (
                self.assertRaisesRegex(ValueError, "hooks"),
                model.register_forward_hook(lambda *args: None),
            ):
                mosaic.from_ase(atoms)

        check_call(success)
        check_call(failure)

    def reject(self, calc, family, reason):
        report = inspect_calculator(calc)
        self.assertEqual(report["family"], family)
        self.assertFalse(report["supported"])
        self.assertRegex(report["reason"], reason)
        with self.assertRaisesRegex(ValueError, reason):
            backend_from_calculator(calc)


@unittest.skipUnless(installed("mace"), "requires the MACE extra")
class MACE(Live):
    def test_multihead_and_overrides(self):
        import torch
        from ase.calculators.emt import EMT
        from ase.calculators.mixing import SumCalculator
        from mace.calculators import MACECalculator

        from tests._models import architecture

        model, head = architecture(1)
        calc = MACECalculator(models=model, head=head, device="cpu", default_dtype="float64")
        atoms = crystal()
        self.exercise("mace", atoms, calc, model, {"head": "1"}, promoted=False, tol=2e-11)

        unused = EMT()
        atoms.calc = unused
        with patch("mosaic.backends._snapshot", side_effect=AssertionError("opened checkpoint")):
            actual = mosaic.from_ase(
                atoms,
                calculator=calc,
                head=head,
                engine="projected",
                acceleration="off",
                row_batch=1,
            )
        self.assertIs(atoms.calc, unused)
        self.assertEqual(actual.metadata["engine"], "projected")
        self.assertEqual(actual.metadata["acceleration_status"], "off")
        self.assertEqual(actual.metadata["head"], head)
        self.assertEqual(backend_from_calculator(calc, acceleration="off").engine, "projected")
        self.assertEqual(
            backend_from_calculator(calc, acceleration="off", engine="auto").engine, "auto"
        )
        with self.assertRaisesRegex(ValueError, "head conflicts"):
            backend_from_calculator(calc, head="0")
        with self.assertRaisesRegex(ValueError, "model"):
            backend_from_calculator(calc, checkpoint="misleading.model")
        self.reject(SumCalculator([calc, unused]), None, "combination")
        for key, value, reason in (
            ("models", [model, model], "committee"),
            ("head", None, "head"),
            ("energy_units_to_eV", 2, "unit"),
            ("length_units_to_A", 0.529, "unit"),
            ("external_field", np.ones(3), "field"),
            ("compute_bec", True, "BEC"),
            ("use_compile", True, "eager"),
            ("r_max", 7.0, "cutoff"),
        ):
            with self.subTest(key=key), patch.object(calc, key, value):
                self.reject(calc, "mace", reason)
        with patch.object(calc.z_table, "zs", [14, 6]):
            self.reject(calc, "mace", "species")
        with patch.object(calc, "models", [torch.jit.script(torch.nn.Linear(3, 1))]):
            self.reject(calc, "mace", "compiled")
        original = torch.get_default_dtype()

        def fail(*args, **kwargs):
            torch.set_default_dtype(torch.float64)
            raise RuntimeError("interrupted")

        with (
            patch("mosaic._weights._private_copy", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            backend_from_calculator(calc)
        self.assertEqual(torch.get_default_dtype(), original)

    def test_live_edits_and_reuse(self):
        import torch
        from mace.calculators import MACECalculator

        from tests._models import architecture

        model, head = architecture(1)
        calc = MACECalculator(
            models=model.float(), head=head, device="cpu", default_dtype="float32"
        )
        atoms = crystal()
        _, old_forces = raw(atoms, calc)
        backend = backend_from_calculator(calc)
        cached = calc.results
        # A continuing fit changes the live energy but leaves the ASE cache stale.
        with torch.no_grad():
            model.scale_shift.scale[1].neg_()
        new = mosaic.from_ase(atoms, calculator=calc)
        old = mosaic.calculate(atoms, backend)
        self.assertIsNone(atoms.calc)
        self.assertIs(calc.results, cached)
        self.assertNotEqual(old.metadata["sha256"], new.metadata["sha256"])
        self.assertTrue(new.metadata["ase_calculator"]["promoted_to_float64"])
        np.testing.assert_allclose(old.forces, old_forces, atol=1e-5, rtol=0)
        np.testing.assert_allclose(old.B, -new.B, atol=2e-11, rtol=0)
        energy, forces = raw(atoms, calc)
        self.assertAlmostEqual(new.metadata["energy_eV"], energy, delta=1e-5)
        np.testing.assert_allclose(new.forces, forces, atol=1e-5, rtol=0)

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_MACE") == "1", "opt in to MACE-OMAT")
    def test_omat(self):
        from mace.calculators import MACECalculator

        from mosaic.checkpoints import OMAT_MEDIUM

        path = os.environ["MACE_CHECKPOINT"]
        self.assertEqual(mosaic.identify(path)["sha256"], OMAT_MEDIUM)
        calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64")
        self.exercise(
            "mace",
            crystal(6.32, 2.35),
            calc,
            calc.models[0],
            {"head": "default"},
            promoted=False,
            tol=2e-10,
        )


@unittest.skipUnless(installed("nequip"), "requires the NequIP extra")
class NequIP(Live):
    def setUp(self):
        import torch

        from mosaic._trained import default_dtype
        from mosaic.nequip import _initialize

        self.enterContext(default_dtype(torch.float64))
        _initialize()

    def test_species_and_directed_cutoffs(self):
        from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform
        from nequip.integrations.ase import NequIPCalculator
        from nequip.model import NequIPGNNModel

        from tests._models import CUTOFF, LIMITS, SPECIES

        names = ["carbonSite", "siliconSite"]
        model = NequIPGNNModel(
            seed=333,
            model_dtype="float64",
            r_max=CUTOFF,
            type_names=names,
            per_edge_type_cutoff=LIMITS,
            num_layers=2,
            l_max=1,
            num_features=[5, 3],
            radial_mlp_depth=1,
            radial_mlp_width=8,
            readout_mlp_hidden_layers_depth=1,
            avg_num_neighbors=2.0,
            per_type_energy_shifts={"carbonSite": 0.15, "siliconSite": -0.2},
            per_type_energy_scales=1.0,
            do_derivatives=True,
        ).eval()
        mapper = ChemicalSpeciesToAtomTypeMapper(names, SPECIES)
        neighbors = NeighborListTransform(CUTOFF, LIMITS, names, backend="ase")
        calc = NequIPCalculator(model, "cpu", transforms=[mapper, neighbors])
        self.exercise(
            "nequip", crystal(), calc, model, {"species_map": SPECIES}, promoted=False, tol=2e-11
        )
        with self.assertRaisesRegex(ValueError, "species_map conflicts"):
            backend_from_calculator(calc, species_map={"C": "siliconSite"})
        with patch.object(mapper, "model_type_names", names[::-1]):
            self.reject(calc, "nequip", "species")
        with patch.object(neighbors, "_pruner", None):
            self.reject(calc, "nequip", "pruning")
        with patch.object(neighbors, "r_max", 2.0):
            self.reject(calc, "nequip", "cutoff")
        with patch.object(calc, "transforms", [mapper, neighbors, lambda data: data]):
            self.reject(calc, "nequip", "transforms")
        with patch.object(calc, "length_units_to_A", 10.0):
            self.reject(calc, "nequip", "unit")

    @unittest.skipUnless(os.getenv("MOSAIC_TEST_NEQUIP") == "1", "opt in to NequIP-OAM-S")
    def test_package(self):
        from nequip.integrations.ase import NequIPCalculator
        from nequip.integrations.utils import basic_transforms
        from nequip.model.saved_models import load_saved_model

        from mosaic.checkpoints import NEQUIP

        path = os.environ["NEQUIP_CHECKPOINT"]
        if NEQUIP.get(mosaic.identify(path)["sha256"]) != "NequIP-OAM-S":
            self.skipTest("requires the catalogued NequIP-OAM-S package")
        model = load_saved_model(path).eval().requires_grad_(False)
        mapping = {"C": "C", "Si": "Si"}
        transforms = basic_transforms(
            model.metadata, float(model.metadata["r_max"]), model.type_names, mapping
        )
        calc = NequIPCalculator(model, "cpu", transforms=transforms)
        self.exercise(
            "nequip",
            crystal(6.32, 2.35),
            calc,
            model,
            {"species_map": mapping},
            promoted=True,
            tol=1e-5,
        )


@unittest.skipUnless(installed("sevenn"), "requires the SevenNet extra")
class SevenNet(Live):
    def test_model_instance(self):
        import torch
        from sevenn.calculator import SevenNetCalculator, SevenNetD3Calculator

        from mosaic._trained import default_dtype
        from tests._models import _sevennet

        with torch.random.fork_rng(devices=[]), default_dtype(torch.float32):
            torch.random.default_generator.manual_seed(74)
            model = _sevennet()[0]
            calc = SevenNetCalculator(model=model, file_type="model_instance", device="cpu")
            self.exercise(
                "sevennet", crystal(), calc, model, {"modal": None}, promoted=True, tol=1e-5
            )
        # Identify the composite without constructing its CUDA-only D3 implementation.
        self.reject(object.__new__(SevenNetD3Calculator), "sevennet", "additional terms")

    def test_modality(self):
        import sevenn
        from sevenn.calculator import SevenNetCalculator

        from mosaic.checkpoints import SEVENNET

        path = (
            Path(sevenn.__file__).parent
            / "pretrained_potentials/SevenNet_MF_0/checkpoint_sevennet_mf_0.pth"
        )
        self.assertEqual(SEVENNET[mosaic.identify(path)["sha256"]], "SevenNet-MF-0")
        calc = SevenNetCalculator(model=path, device="cpu", modal="PBE")
        self.exercise(
            "sevennet",
            crystal(6.2, 2.74),
            calc,
            calc.model,
            {"modal": "PBE"},
            promoted=True,
            tol=1e-5,
        )
        with self.assertRaisesRegex(ValueError, "modal conflicts"):
            backend_from_calculator(calc, modal="R2SCAN")
        with patch.object(calc, "modal", None):
            self.reject(calc, "sevennet", "modal")
        with patch.object(calc, "cutoff", 4.25):
            self.reject(calc, "sevennet", "cutoff")
        with patch.object(calc, "type_map", {6: 0}):
            self.reject(calc, "sevennet", "species")
        with patch.object(calc.model, "z_to_onehot_tensor", calc.model.z_to_onehot_tensor.flip(0)):
            self.reject(calc, "sevennet", "species lookup")
        with patch.object(calc.model.reduce_total_enegy, "constant", 2.0):
            self.reject(calc, "sevennet", "reduction")


@unittest.skipUnless(installed("chgnet"), "requires the CHGNet extra")
class CHGNet(Live):
    def test_intensive(self):
        import chgnet
        from chgnet.model.dynamics import CHGNetCalculator

        from mosaic.checkpoints import CHGNET

        path = Path(chgnet.__file__).parent / "pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
        self.assertEqual(CHGNET[mosaic.identify(path)["sha256"]], "CHGNet-0.3.0")
        calc = CHGNetCalculator.from_file(str(path), use_device="cpu")
        self.exercise("chgnet", crystal(6.85, 2.27), calc, calc.model, {}, promoted=True, tol=1e-5)
        with patch.object(calc.model, "mlp_first", False):
            self.reject(calc, "chgnet", "additive")
        with patch.object(calc.model.graph_converter, "on_isolated_atoms", "error"):
            backend = backend_from_calculator(calc)
            with self.assertRaisesRegex(ValueError, "empty support"):
                mosaic.plan(crystal(16.0, 8.0), backend)
