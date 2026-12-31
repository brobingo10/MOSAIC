"""Five-layer TACE adapter for fixed-geometry, image-resolved energy derivatives."""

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


def _neighbor_limit(model):
    # TACE 0.2.0 keeps this field even on its uncapped matscipy path. Admit
    # a finite value only for structures whose full graph fits that limit.
    cap = model.get_max_neighbors()
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("expected a positive integer max_neighbors or None")
    return cap


def _environment():
    if version("tace") != "0.2.0" or version("e3nn") != "0.6.0":
        raise ValueError("this adapter requires TACE 0.2.0 and e3nn 0.6.0")
    if any(
        os.environ.get("TACE_USE_" + mode, "0") != "0"
        for mode in ("OEQ", "CUE", "EQT", "COMPILE", "MATRIX_WEIGHT", "DENS")
    ):
        raise ValueError("TACE acceleration and alternative weight or density flags must be off")


def _load(checkpoint, device, sha256, trust_checkpoint):
    import torch

    from ._tace.layout import validate
    from ._trained import state_signature
    from ._weights import model_source, restore

    with model_source(checkpoint, "tace", sha256=sha256, trust_checkpoint=trust_checkpoint) as (
        source,
        digest,
    ):
        _environment()
        from tace.models import TensorModel

        from .tece import _construct

        # The native factory imports classes selected by the configuration.
        # _construct restricts those targets before calling it. The state
        # loader checks fitted values after restoration, including FP64 fits.
        model = restore(source, _construct)
        if type(model) is not TensorModel:
            raise ValueError("expected a native TACE TensorModel")
        model.requires_grad_(False).eval().double()
        model.reset_target_property(["energy"])
        validate(model)
        if state_signature(model) is None:
            raise ValueError("TACE requires a frozen, uninstrumented model")
        if any(
            t.is_floating_point() and not torch.isfinite(t).all()
            for t in (*model.parameters(), *model.buffers())
        ):
            raise ValueError("nonfinite TACE parameter or buffer")
    return model.to(device), digest


class _Plan:
    """Retain the weight-free TACE.plan(crystal) class call."""

    def __get__(self, backend, owner):
        if backend is None:
            return plan
        return backend._plan


class TACE:
    """Frozen 64-channel TACE. Use convention="legacy" to reproduce MOSAIC 0.1."""

    name = "tace"
    _policy = None
    plan = _Plan()
    cutoff = CUTOFF
    depth = 5

    def describe(self):
        return {
            "backend": "mosaic.tace",
            "model": "TACE-OAM-L" if self.sha256 == CHECKPOINT else "TACE",
            "sha256": self.sha256,
            "sha256_kind": self.digest_kind,
            "checkpoint_format": "torch-checkpoint",
            **self.source,
            "cutoff_A": self.cutoff,
            "layers": self.depth,
            "convention": self.convention,
            "atomic_numbers": sorted(map(int, self.model.get_torch_element().zs)),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }

    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        tile=256,
        convention="native",
        sha256=None,
        trust_checkpoint=False,
    ):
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
        from ._weights import provenance

        self.source, self.digest_kind = provenance(checkpoint)
        self.model, self.sha256 = _load(checkpoint, self.device, sha256, trust_checkpoint)
        self.cutoff = float(self.model.get_cutoff())
        self.max_neighbors = _neighbor_limit(self.model)
        self.constants = match_oeq(self) if convention == "legacy" else (0, 0.0)

    def _support(self, crystal):
        if not set(crystal.numbers).issubset(self.model.get_torch_element().zs):
            raise ValueError("unsupported element for this TACE model")
        i, j, s, gap = periodic_graph(crystal.to_ase(), self.cutoff)
        support = Support(len(crystal), i, j, s, self.depth)
        if self.max_neighbors != _neighbor_limit(self.model):
            raise ValueError("TACE max_neighbors changed after loading")
        if self.max_neighbors is not None and support.degree > self.max_neighbors:
            raise ValueError("periodic radius graph exceeds TACE max_neighbors")
        return support, gap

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
            raise ValueError("unsupported element for this TACE model")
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
        support, gap = prepared or self._support(crystal)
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
            "cutoff_A": self.cutoff,
            "cutoff_gap_A_capped": gap,
            "energy_eV": jet.energy,
            "plan": support.cost(2304),
        }
        return IFCs(crystal, r, b, meta, jet.forces.cpu().numpy())
