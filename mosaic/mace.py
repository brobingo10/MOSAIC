"""Native MACE energy layers on independent receiver and sender image slots."""

import os
from importlib.metadata import version

import torch

from ._trained import TrainedBackend, incoming_edges, model_source

OMAT_MEDIUM = "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"


def _load(checkpoint, sha256, trust_checkpoint):
    with model_source(
        checkpoint, {OMAT_MEDIUM}, sha256=sha256, trust_checkpoint=trust_checkpoint, suffix=".model"
    ) as (source, digest):
        if version("mace-torch") != "0.3.17" or version("e3nn") != "0.4.4":
            raise ValueError("requires mace-torch 0.3.17 and e3nn 0.4.4 in the MACE environment")
        # MACE sets this process-wide variable on import.
        key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        original = os.environ.get(key)
        try:
            from mace import modules

            model = (
                source
                if isinstance(source, torch.nn.Module)
                else torch.load(source, map_location="cpu", weights_only=False)
            )
        finally:
            if original is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original

    if type(model) not in (modules.MACE, modules.ScaleShiftMACE) or hasattr(
        model, "joint_embedding"
    ):
        raise ValueError("requires local MACE or ScaleShiftMACE without extra inputs")
    allowed = (
        modules.RealAgnosticInteractionBlock,
        modules.RealAgnosticResidualInteractionBlock,
        modules.RealAgnosticDensityInteractionBlock,
        modules.RealAgnosticDensityResidualInteractionBlock,
        modules.RealAgnosticAttResidualInteractionBlock,
        modules.RealAgnosticResidualNonLinearInteractionBlock,
    )
    depth = len(model.interactions)
    if (
        depth < 1
        or int(model.num_interactions) != depth
        or len(model.products) != depth
        or len(model.readouts) not in (1, depth)
        or any(
            type(layer) not in allowed or hasattr(layer, "conv_fusion")
            for layer in model.interactions
        )
        or any(type(p) is not modules.EquivariantProductBasisBlock for p in model.products)
        or any(
            type(r)
            not in (
                modules.LinearReadoutBlock,
                modules.NonLinearReadoutBlock,
                modules.NonLinearBiasReadoutBlock,
            )
            for r in model.readouts
        )
    ):
        raise ValueError("unsupported MACE interaction, product or readout")
    for module in model.modules():
        if any(
            getattr(getattr(module, key, None), "enabled", False)
            for key in ("cueq_config", "oeq_config")
        ):
            raise ValueError("requires unfused native e3nn MACE modules")
    return model, digest


class MACE(TrainedBackend):
    """Reusable native, local MACE checkpoint. By default trust only OMAT-0-medium.

    A custom sha256 authorizes unpickling that exact checkpoint. Select a named
    head explicitly for multi-head models. Native e3nn, eV and Å are required.
    mace_fast=True requests the pinned OMAT bond response when eligible.
    Other valid inputs retain the generic engine, including its row_batch.
    """

    name = "mace"
    packages = ("mace-torch",)
    center_first = False

    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        tile=256,
        head=None,
        sha256=None,
        trust_checkpoint=False,
        row_batch=None,
        mace_fast=False,
    ):
        if type(mace_fast) is not bool:
            raise ValueError("mace_fast must be a boolean")
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch)
        model, self.sha256 = _load(checkpoint, sha256, trust_checkpoint)
        # Single-head exports from before the introduction of named heads
        # omit this attribute. Validate the actual number of reference rows.
        heads = list(getattr(model, "heads", ("Default",)))
        offsets = torch.atleast_2d(model.atomic_energies_fn.atomic_energies)
        if (
            not all(isinstance(h, str) for h in heads)
            or len(set(heads)) != len(heads)
            or offsets.shape != (len(heads), len(model.atomic_numbers))
        ):
            raise ValueError("inconsistent MACE head or atomic-energy metadata")
        self.heads = heads
        if head is None and len(heads) == 1:
            head = heads[0]
        if heads.count(head) != 1:
            raise ValueError(f"choose exactly one MACE head from {heads}")
        self.head = head
        self.head_index = heads.index(head)
        self.cutoff = float(model.r_max)
        self.depth = len(model.interactions)
        self.species = {z: i for i, z in enumerate(model.atomic_numbers.tolist())}
        if len(self.species) != len(model.atomic_numbers):
            raise ValueError("duplicate MACE atomic numbers")
        self._prepare(model)
        self.mace_fast = mace_fast
        self._omat_state = None
        if mace_fast and self.digest_kind == "file" and self.sha256 == OMAT_MEDIUM:
            from ._omat import state_signature

            self._omat_state = state_signature(self.model)

    def _build_on_support(self, crystal, support, types, meta):
        if self.mace_fast:
            from . import _omat

            reason = _omat.ineligible(self, support)
            if reason is None:
                return _omat.build(self, crystal, support, types, meta)
            meta.update(mace_engine="generic", mace_fallback=reason)
        return super()._build_on_support(crystal, support, types, meta)

    def _step(self, attrs, heads, k, sites, state, vectors):
        """Apply a trained layer on a star. Only row zero is a receiver.

        Each sender gets a distinct feature slot, even for a self-image.
        The final channel carries earlier readouts locally via the center.
        """
        model = self.model
        species = attrs[sites]
        edges = incoming_edges(sites).flip(0)
        # MACE's spherical harmonics take receiver minus sender.
        lengths = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
        radial, cutoff = model.radial_embedding(lengths, species, edges, model.atomic_numbers)
        messages, skip = model.interactions[k - 1](
            node_attrs=species,
            node_feats=state[:, :-1],
            edge_attrs=model.spherical_harmonics(-vectors),
            edge_feats=radial,
            edge_index=edges,
            cutoff=cutoff,
            first_layer=(k == 1),
        )
        h = model.products[k - 1](
            node_feats=messages[:1], sc=None if skip is None else skip[:1], node_attrs=species[:1]
        )
        energy = state[0, -1:]
        if k == 1 and hasattr(model, "pair_repulsion"):
            energy = (
                energy + model.pair_repulsion_fn(lengths, species, edges, model.atomic_numbers)[:1]
            )
        if len(model.readouts) == self.depth or k == self.depth:
            readout = model.readouts[k - 1 if len(model.readouts) > 1 else 0]
            energy = energy + readout(h, heads)[:, self.head_index]
        if k < self.depth:
            return torch.cat((h[0], energy))
        if hasattr(model, "scale_shift"):
            energy = model.scale_shift(energy, heads)
        return energy + model.atomic_energies_fn(species[:1])[:, self.head_index]

    def _inputs(self, types):
        attrs = torch.nn.functional.one_hot(types, len(self.species)).double()
        h = self.model.node_embedding(attrs)
        embedding = torch.cat((h, h.new_zeros(len(h), 1)), dim=1)
        heads = torch.tensor([self.head_index], device=self.device)

        def step(k, sites, state, vectors):
            return self._step(attrs, heads, k, sites, state, vectors)

        return embedding, step

    def _details(self):
        return {
            "model": "MACE-OMAT-0-medium"
            if self.sha256 == OMAT_MEDIUM
            else type(self.model).__name__,
            "head": self.head,
            "heads": list(self.heads),
            "interactions": [type(layer).__name__ for layer in self.model.interactions],
            "readouts": [type(layer).__name__ for layer in self.model.readouts],
            "pair_repulsion": hasattr(self.model, "pair_repulsion"),
        }
