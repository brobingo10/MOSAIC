"""Fit small native Si-C models, then check reloaded IFCs against the original models.

These deliberately small synthetic fits test architecture coverage and precision.
They have no intended use as physical SiC potentials.
"""

import hashlib
import random
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.io import read, write

from mosaic import calculate, load_backend, validate
from mosaic._comparison import TOL, compare
from mosaic._native import (
    candidates,
    direct,
    mace_energy,
    nequip_energy,
    residue_table,
    sevennet_energy,
)
from mosaic._trained import default_dtype
from tests._compare import wrap_test

SEED = 314159
STEPS = 10
CUTOFF = 2.65
SPECIES = {"Si": "siliconSite", "C": "carbonSite"}
LIMITS = {"siliconSite": {"carbonSite": 1.96}, "carbonSite": {"siliconSite": 2.45}}


def _cell(a, xyz):
    return Atoms(
        "SiC",
        positions=[[0, 0, 0], xyz],
        pbc=True,
        cell=[[0, a, a], [a, 0, a], [a, a, 0]],
    )


def _mace(*, density=False, correlation=2):
    from mace import modules

    # Import MACE before e3nn 0.4.4 for its bundled Torch constants.
    from e3nn import o3  # isort: skip

    net = modules.ScaleShiftMACE(
        r_max=CUTOFF,
        num_bessel=4,
        num_polynomial_cutoff=6,
        max_ell=1,
        interaction_cls_first=modules.RealAgnosticDensityInteractionBlock
        if density
        else modules.RealAgnosticAttResidualInteractionBlock,
        interaction_cls=modules.RealAgnosticDensityResidualInteractionBlock
        if density
        else modules.RealAgnosticResidualNonLinearInteractionBlock,
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("4x0e + 4x1o"),
        MLP_irreps=o3.Irreps("5x0e"),
        atomic_energies=np.array([0.15, -0.2]),
        avg_num_neighbors=4.0,
        atomic_numbers=[6, 14],
        correlation=correlation,
        gate=torch.nn.functional.silu,
        radial_MLP=[8, 8],
        atomic_inter_shift=0.03,
        atomic_inter_scale=1.5,
        readout_cls=modules.NonLinearReadoutBlock if density else modules.NonLinearBiasReadoutBlock,
        distance_transform="Agnesi",
        pair_repulsion=True,
    )
    return net, partial(mace_energy, net), partial(torch.save, net)


def _nequip(training_file, seed=SEED):
    from lightning import Trainer
    from nequip.train.lightning import NequIPLightningModule
    from nequip.utils import get_current_code_versions
    from nequip.utils.global_state import set_global_state

    set_global_state()
    type_names = ["carbonSite", "siliconSite"]
    module = NequIPLightningModule(
        model={
            "_target_": "nequip.model.NequIPGNNModel",
            "seed": seed,
            "model_dtype": "float64",
            "r_max": CUTOFF,
            "type_names": type_names,
            "per_edge_type_cutoff": LIMITS,
            "num_layers": 3,
            "l_max": 1,
            "num_features": [5, 3],
            "radial_mlp_depth": 1,
            "radial_mlp_width": 8,
            "readout_mlp_hidden_layers_depth": 1,
            "avg_num_neighbors": {"carbonSite": 4.0, "siliconSite": 1.0},
            "per_type_energy_shifts": {"carbonSite": 0.15, "siliconSite": -0.20},
            "per_type_energy_scales": {"carbonSite": 0.8, "siliconSite": 1.1},
            "do_derivatives": False,
        },
        num_datasets={"train": 1, "val": 1, "test": 0},
        info_dict={
            "versions": get_current_code_versions(verbose=False),
            "data": {
                "_target_": "nequip.data.datamodule.ASEDataModule",
                "seed": seed,
                "train_file_path": str(training_file.resolve()),
                "val_file_path": str(training_file.with_name("heldout.extxyz").resolve()),
                "transforms": [
                    {
                        "_target_": "nequip.data.transforms.ChemicalSpeciesToAtomTypeMapper",
                        "model_type_names": type_names,
                        "chemical_species_to_atom_type_map": SPECIES,
                    },
                    {
                        "_target_": "nequip.data.transforms.NeighborListTransform",
                        "r_max": CUTOFF,
                        "type_names": type_names,
                        "per_edge_type_cutoff": LIMITS,
                        "backend": "ase",
                    },
                ],
            },
            "training_module": {"_target_": "nequip.train.lightning.NequIPLightningModule"},
        },
    )
    net = module.model["sole_model"]

    def export(path):
        trainer = Trainer(
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.strategy.connect(module)
        trainer.save_checkpoint(path, weights_only=True)

    return net, partial(nequip_energy, net, species_map=SPECIES), export


def _sevennet(*, skip="nequip", bias=True):
    import sevenn
    from sevenn import _keys as keys
    from sevenn._const import DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG
    from sevenn.model_build import build_E3_equivariant_model

    config = deepcopy(DEFAULT_E3_EQUIVARIANT_MODEL_CONFIG)
    config.update(
        {
            "version": sevenn.__version__,
            keys.CUTOFF: CUTOFF,
            keys.NUM_SPECIES: 2,
            keys.TYPE_MAP: {14: 0, 6: 1},
            keys.NODE_FEATURE_MULTIPLICITY: 4,
            keys.LMAX: 1,
            keys.NUM_CONVOLUTION: 2,
            keys.CONV_DENOMINATOR: [2.0, 2.0],
            keys.CONVOLUTION_WEIGHT_NN_HIDDEN_NEURONS: [8],
            keys.SHIFT: [-0.2, 0.15],
            keys.SCALE: [1.1, 0.8],
            keys.TRAIN_SHIFT_SCALE: True,
            keys.SELF_CONNECTION_TYPE: skip,
            keys.READOUT_AS_FCN: True,
            keys.READOUT_FCN_HIDDEN_NEURONS: [6],
            keys.READOUT_FCN_ACTIVATION: "silu",
            keys.USE_BIAS_IN_LINEAR: bias,
        }
    )
    net = build_E3_equivariant_model(config)
    net.set_is_batch_data(False)

    def export(path):
        torch.save({"config": config, "model_state_dict": net.state_dict(), "epoch": STEPS}, path)

    return net, partial(sevennet_energy, net), export


def _fit(net, energy, training_file):
    structures = [
        _cell(2.25, [0.97, 1.02, 1.09]),
        _cell(2.33, [1.04, 1.03, 1.10]),
        _cell(2.37, [1.03, 1.13, 1.08]),
    ]
    targets = torch.tensor([0.25, 0.15, 0.10], dtype=torch.float64)
    for atoms, value in zip(structures, targets, strict=True):
        atoms.info["energy"] = value.item()
    write(training_file, structures)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.005)
    history = []
    for step in range(STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        predicted = torch.stack([energy(atoms)[0] for atoms in structures])
        loss = (predicted - targets).square().mean()
        history.append(loss.item())
        if step < STEPS:
            loss.backward()
            optimizer.step()
    if not np.all(np.isfinite(history)) or history[-1] >= history[0]:
        raise ValueError(f"fit did not lower the training loss: {history}")
    return history


FACTORIES = {
    "mace": (_mace, ".model"),
    "nequip": (_nequip, ".ckpt"),
    "sevennet": (_sevennet, ".pth"),
}


def run(name, directory):
    """Create new, unpinned weights. Differentiate the training model before serialization."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    factory, suffix = FACTORIES[name]
    path = directory / ("fit" + suffix)
    frame = directory / "heldout.extxyz"
    training_file = directory / "training.extxyz"
    write(frame, _cell(2.30, [1.0, 1.05, 1.11]))
    atoms = read(frame)
    options = {}
    limits = None
    if name == "nequip":
        options = {"species_map": SPECIES}
        limits = np.array([[CUTOFF, 1.96], [2.45, CUTOFF]])
    depth = 3 if name == "nequip" else 2
    repeats = (2 * depth + 1,) * 3
    table = residue_table(candidates(atoms, CUTOFF, depth, limits), repeats)
    with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
        torch.manual_seed(SEED)
        net, energy, export = factory(training_file) if name == "nequip" else factory()
        net.double().eval()
        history = _fit(net, energy, training_file)
        net.requires_grad_(False)
        original = direct(energy, atoms, repeats)
        export(path)

    # The caller may continue training. Passing the native model must leave
    # training state, parameter flags and weights untouched.
    net.train()
    live = load_backend(name, model=net, **options)
    in_memory = calculate(atoms, live)
    if not net.training or live.model.training:
        raise ValueError("the live model was not isolated from the caller")
    live_check = compare(in_memory, repeats, original, table)
    if any(not np.isfinite(v) or v >= TOL for v in live_check["max_abs"].values()):
        raise ValueError(f"in-memory model disagrees with native derivatives: {live_check}")

    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model = load_backend(name, path, sha256=digest, tile=4, **options)
    fc = calculate(atoms, model)
    result = compare(fc, repeats, original, table)
    result["max_abs"].update(wrap_test(atoms, fc, model))
    if any(not np.isfinite(v) or v >= TOL for v in result["max_abs"].values()):
        raise ValueError(f"disagreement with original pre-save model: {result}")
    other = validate(fc, model, method="direct")
    result.update(
        case="custom-" + name,
        training_mse_eV2=history,
        seed=SEED,
        steps=STEPS,
        source="native model before serialization",
        metadata=fc.metadata,
        tolerance=TOL,
        reloaded_native_max_abs=other["max_abs"],
        live_model={"state_sha256": live.sha256, "max_abs": live_check["max_abs"]},
    )
    if name == "nequip":
        # Exercise the upstream portable format too. Compare both loaded
        # models with the same pre-serialization rows, with no double counting.
        from nequip.scripts.package import main as package

        packed = directory / "fit.nequip.zip"
        with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
            package(["build", str(path), str(packed)])
        exported = calculate(atoms, name, checkpoint=packed, trust_checkpoint=True, **options)
        checked = compare(exported, repeats, original, table)
        if any(not np.isfinite(v) or v >= TOL for v in checked["max_abs"].values()):
            raise ValueError(f"packaged model disagrees with pre-save model: {checked}")
        np.testing.assert_array_equal(fc.R, exported.R)
        np.testing.assert_allclose(fc.B, exported.B, rtol=0, atol=1e-12)
        np.testing.assert_allclose(fc.forces, exported.forces, rtol=0, atol=1e-12)
        result["package"] = {"sha256": exported.metadata["sha256"], "max_abs": checked["max_abs"]}
    root = directory / ("custom-" + name)
    fc.save(root.with_suffix(".ifc.npz"))
    return result


def architecture(index, *, plain=False, **overrides):
    # e3nn 0.4.4 stores slices alongside its installed angular constants.
    with torch.serialization.safe_globals([slice]):
        from e3nn import o3
        from mace import modules

    def layer(name):
        return getattr(modules, f"RealAgnostic{name}InteractionBlock")

    rng = random.Random(46)
    for _ in range(index + 1):
        second, first = rng.choices(["Density", "", "DensityResidual", "Residual"], k=2)
    if index >= 24:
        if index % 3 != 1:
            first = "ResidualNonLinear"
        if index % 3 != 2:
            second = "ResidualNonLinear"
    heads = 1 + index % 2
    config = {
        "r_max": 2.35,
        "num_bessel": 5,
        "num_polynomial_cutoff": 5,
        "max_ell": index % 3 + 1,
        "interaction_cls_first": layer(first),
        "interaction_cls": layer(second),
        "num_interactions": index % 3 + 2,
        "num_elements": 2,
        "hidden_irreps": o3.Irreps("6x0e+6x1o"),
        "MLP_irreps": o3.Irreps("4x0e"),
        "atomic_energies": np.array([[0.1, 0.15]] * heads),
        "avg_num_neighbors": 4.0,
        "atomic_numbers": [6, 14],
        "correlation": 2 + index % 2,
        "gate": torch.nn.functional.silu,
        "radial_MLP": [8, 8],
        "heads": [str(j) for j in range(heads)],
        "atomic_inter_shift": [0.03] * heads,
        "atomic_inter_scale": [1.25] * heads,
        "apply_cutoff": index % 4 < 2,
        "use_reduced_cg": bool((index // 2) % 2),
        "use_agnostic_product": index % 7 == 0,
        "use_last_readout_only": index % 4 == 0,
        "pair_repulsion": index % 5 == 0,
    }
    with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
        torch.random.default_generator.manual_seed(88 + index)
        config.update(overrides)
        if plain:
            del config["atomic_inter_scale"], config["atomic_inter_shift"]
            model = modules.MACE(**config)
        else:
            model = modules.ScaleShiftMACE(**config)
        with torch.no_grad():
            for layer_ in model.interactions:
                if hasattr(layer_, "beta"):
                    # Exercise the learned density, which starts at zero.
                    layer_.beta.fill_(0.6)
    return model, str(heads - 1)


def copper_chain():
    return Atoms(
        "Cu",
        positions=[[0.12, 0.2, -0.3]],
        cell=[[2.47, 0.22, -0.13], [0.0, 12.0, 0.0], [0.0, 0.0, 13.0]],
        pbc=True,
    )
