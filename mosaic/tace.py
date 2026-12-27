"""TACE-OAM-L adapter for fixed-geometry, image-resolved energy derivatives."""

import os
from importlib.metadata import version

import numpy as np

from ._support import Support, periodic_graph
from .backends import _record_execution
from .checkpoints import TACE_OAM_L as CHECKPOINT
from .ifc import Crystal, IFCs

CUTOFF = 6.0


def plan(crystal: Crystal):
    """Structural cost indicators only. Need ASE and matscipy, no weights or torch."""
    i, j, s, gap = periodic_graph(crystal.to_ase(), CUTOFF)
    return dict(
        Support(len(crystal), i, j, s, depth=5).cost(2304),
        cutoff_gap_A_capped=gap,
        backend="mosaic.tace",
        engine="tace",
        acceleration_status="unchecked",
        acceleration_reason="weight-free TACE estimate only. Supply a checkpoint to check eligibility.",
    )


def _environment():
    if version("tace") != "0.2.0" or version("e3nn") != "0.6.0":
        raise ValueError("this adapter requires TACE 0.2.0 and e3nn 0.6.0")
    if any(
        os.environ.get("TACE_USE_" + mode, "0") != "0"
        for mode in ("OEQ", "CUE", "EQT", "COMPILE", "MATRIX_WEIGHT", "DENS")
    ):
        raise ValueError("TACE acceleration and alternative weight or density flags must be off")


def _load(checkpoint, device):
    import torch

    _environment()
    from ._weights import model_source

    with model_source(checkpoint, "tace", sha256=None, trust_checkpoint=False) as (source, digest):
        if digest != CHECKPOINT:
            raise ValueError("expected the pinned TACE-OAM-L.pt checkpoint, SHA-256 mismatch")
        params = torch.load(source.path, map_location="cpu", weights_only=True)

    from tace.lightning import create_model
    from tace.utils.utils import torch_default_dtype

    weights = params.pop("state_dict")
    with torch.random.fork_rng(devices=[]), torch_default_dtype(torch.float32):
        model = create_model(**params)
    model.load_state_dict(weights, strict=True)
    del weights, params
    model.requires_grad_(False).eval().double().to(device)
    model.reset_target_property(["energy"])
    if any(hasattr(l.rejector, "fused_tp") for l in model.readout_fn.representation.interactions):
        raise ValueError("requires native e3nn interactions")
    return model


class _Plan:
    """Retain the weight-free TACE.plan(crystal) class call."""

    def __get__(self, backend, owner):
        if backend is None:
            return plan
        return backend._plan


class TACE:
    """Frozen OAM-L. Use convention="legacy" to reproduce MOSAIC 0.1."""

    name = "tace"
    _policy = None
    plan = _Plan()
    sha256 = CHECKPOINT
    cutoff = CUTOFF
    depth = 5

    def describe(self):
        return {
            "backend": "mosaic.tace",
            "model": "TACE-OAM-L",
            "sha256": CHECKPOINT,
            "sha256_kind": "file",
            "checkpoint_format": "torch-checkpoint",
            "cutoff_A": CUTOFF,
            "layers": self.depth,
            "convention": self.convention,
            "atomic_numbers": sorted(map(int, self.model.get_torch_element().zs)),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }

    def __init__(self, checkpoint, *, device="cpu", tile=256, convention="native"):
        import torch

        from ._tace.linearize import match_oeq

        if type(tile) is not int or tile <= 0:
            raise ValueError("tile must be a positive integer")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA device")
        if convention not in ("native", "legacy"):
            raise ValueError("convention must be native or legacy")
        self.convention = convention
        self.tile = tile
        self.model = _load(checkpoint, self.device)
        self.constants = match_oeq(self) if convention == "legacy" else (0, 0.0)

    def _support(self, crystal):
        i, j, s, gap = periodic_graph(crystal.to_ase(), self.cutoff)
        return Support(len(crystal), i, j, s, self.depth), gap

    def _plan(self, crystal):
        if self._policy is not None:
            info = self._policy.resolve(self, crystal).describe()
        else:
            info = self._baseline_plan(crystal)
        return _record_execution(self, info)

    def _baseline_plan(self, crystal, prepared=None):
        support, gap = prepared or self._support(crystal)
        return dict(support.cost(2304), cutoff_gap_A_capped=gap, engine="tace")

    def _batch(self, atoms):
        import torch
        from tace.dataset.graph import from_atoms
        from tace.dataset.quantity import KeySpecification
        from tace.utils.utils import torch_default_dtype
        from torch_geometric.data import Batch

        elements = self.model.get_torch_element()
        if not set(atoms.numbers).issubset(elements.zs):
            raise ValueError("unsupported element for TACE-OAM-L")
        with torch_default_dtype(torch.float64):
            graph = from_atoms(
                elements,
                atoms,
                self.model.get_cutoff(),
                max_neighbors=self.model.get_max_neighbors(),
                keyspec=KeySpecification.from_defaults(),
                target_property=[],
                embedding_property=[],
                training=False,
                neighborlist_backend="matscipy",
            )
        if not np.array_equal(graph.positions.numpy(), atoms.positions):
            raise ValueError("TACE changed input positions")
        return Batch.from_data_list([graph]).to(self.device)

    def build(self, crystal: Crystal) -> IFCs:
        if self._policy is not None:
            fc = self._policy.resolve(self, crystal).run()
        else:
            fc = self._baseline_build(crystal)
        _record_execution(self, fc.metadata)
        return fc

    def _baseline_build(self, crystal, prepared=None):
        import torch
        from tace.utils.utils import torch_default_dtype

        from ._tace.lifted import lift
        from ._tace.linearize import Jet

        atoms = crystal.to_ase()
        if prepared is None:
            i, j, s, gap = periodic_graph(atoms, CUTOFF)
        else:
            support, gap = prepared
            i, j, s = support.src, support.dst, support.S
        batch = self._batch(atoms)
        src, dst = batch.edge_index.cpu().numpy()
        shifts = batch.edge_shifts.cpu().numpy()
        # The forecast and actual batch can order edges differently.
        if sorted(map(tuple, np.column_stack((i, j, s)))) != sorted(
            map(tuple, np.column_stack((src, dst, shifts)))
        ):
            raise ValueError("TACE used a different periodic graph")
        support = Support(len(atoms), src, dst, shifts, depth=5)
        # Legacy results used PyTorch's FP32 default for implicit scalar
        # promotions, even though all weights and tangent buffers were double.
        default = torch.float64 if self.convention == "native" else torch.float32
        with torch_default_dtype(default), torch.enable_grad():
            jet = Jet(self, atoms, batch)
            r, b = lift(jet, support, self.tile)
        meta = {
            **self.describe(),
            "engine": "tace",
            "versions": {k: version(k) for k in ("tace", "torch", "e3nn", "ase", "matscipy")},
            "dtype": "float64",
            "device": str(self.device),
            "tile": self.tile,
            "convention": self.convention,
            "torch_default_dtype": str(default),
            "angular": (
                "FP64 interaction Wigner-3j"
                if self.convention == "legacy"
                else "native checkpoint buffers promoted to FP64"
            ),
            "layers": 5,
            "derivative": "factorized local second variations",
            "updated_buffers": self.constants[0],
            "max_buffer_delta": self.constants[1],
            "cutoff_A": CUTOFF,
            "cutoff_gap_A_capped": gap,
            "energy_eV": jet.energy,
            "plan": support.cost(2304),
        }
        return IFCs(crystal, r, b, meta, jet.forces.cpu().numpy())
