"""TACE-OAM-L adapter. No downloads, Pusher imports, mesh assumptions or relaxations."""

import hashlib
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ._tace.support import Support
from .ifc import Crystal, IFCs

CHECKPOINT = "448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a"
CUTOFF = 6.0


def _graph(atoms):
    from matscipy.neighbours import neighbour_list

    if np.linalg.svd(atoms.cell.array, compute_uv=False).min() < 0.5:
        raise ValueError("reduce ill-conditioned cell before constructing the TACE graph")
    i, j, s, d = neighbour_list("ijSd", atoms, CUTOFF + 0.5)
    if np.any(d < 1e-8):
        raise ValueError("coincident atoms or periodic images")
    gap = float(np.min(np.abs(d - CUTOFF), initial=0.5))
    if gap <= 1e-8:
        raise ValueError("neighbor at the TACE cutoff, fixed-graph Hessian is ambiguous")
    inside = d < CUTOFF
    return i[inside], j[inside], s[inside], gap


def plan(crystal: Crystal):
    """Structural cost indicators only. Need ASE and matscipy, no weights or torch."""
    i, j, s, gap = _graph(crystal.to_ase())
    return dict(Support(len(crystal), i, j, s).cost(), cutoff_gap_A_capped=gap)


def _load(checkpoint, device):
    import torch

    if version("tace") != "0.2.0" or version("e3nn") != "0.6.0":
        raise ValueError("this adapter requires TACE 0.2.0 and e3nn 0.6.0")
    if any(
        os.environ.get("TACE_USE_" + mode, "0") != "0"
        for mode in ("OEQ", "CUE", "EQT", "COMPILE", "MATRIX_WEIGHT", "DENS")
    ):
        raise ValueError("TACE acceleration and alternative weight or density flags must be off")
    # TACE configuration selects classes dynamically. Check the whole file before use.
    with Path(checkpoint).expanduser().open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT:
            raise ValueError("expected the pinned TACE-OAM-L.pt checkpoint, SHA-256 mismatch")
        stream.seek(0)
        params = torch.load(stream, map_location="cpu", weights_only=True)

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


class TACE:
    """A reusable, frozen OAM-L model with the Worker 20 FP64 angular convention."""

    def __init__(self, checkpoint, *, device="cpu", tile=256):
        import torch

        from ._tace.linearize import match_oeq

        if type(tile) is not int or tile <= 0:
            raise ValueError("tile must be a positive integer")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA device")
        self.tile = tile
        self.model = _load(checkpoint, self.device)
        self.constants = match_oeq(self)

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
        import torch

        from ._tace.lifted import lift
        from ._tace.linearize import Jet

        atoms = crystal.to_ase()
        i, j, s, gap = _graph(atoms)
        batch = self._batch(atoms)
        src, dst = batch.edge_index.cpu().numpy()
        shifts = batch.edge_shifts.cpu().numpy()
        # The forecast and actual batch can order edges differently.
        if sorted(map(tuple, np.column_stack((i, j, s)))) != sorted(
            map(tuple, np.column_stack((src, dst, shifts)))
        ):
            raise ValueError("TACE used a different periodic graph")
        support = Support(len(atoms), src, dst, shifts)
        with torch.enable_grad():
            jet = Jet(self, atoms, batch)
        r, b = lift(jet, support, self.tile)
        meta = {
            "backend": "mosaic.tace",
            "model": "TACE-OAM-L",
            "sha256": CHECKPOINT,
            "versions": {k: version(k) for k in ("tace", "torch", "e3nn", "ase", "matscipy")},
            "dtype": "float64",
            "device": str(self.device),
            "tile": self.tile,
            "angular": "FP64 interaction Wigner-3j",
            "updated_buffers": self.constants[0],
            "max_buffer_delta": self.constants[1],
            "cutoff_A": CUTOFF,
            "cutoff_gap_A_capped": gap,
            "energy_eV": jet.energy,
            "plan": support.cost(),
        }
        return IFCs(crystal, r, b, meta, jet.forces.cpu().numpy())
