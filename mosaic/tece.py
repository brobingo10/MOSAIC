"""Native local TECE receivers with equivariant convolution and SO(2) attention."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.functional import one_hot

from ._trained import ReceiverLayers, default_dtype
from ._weights import model_source, restore
from .checkpoints import TECE as MODELS
from .tace import _environment, _neighbor_limit


def _construct(params, state):
    from tace.lightning import create_model

    required = {"cfg", "statistics", "target_property", "embedding_property"}
    if not required <= params.keys() or not isinstance(params["cfg"], dict):
        raise ValueError("expected a complete native TACE/TECE training configuration")
    cfg = params["cfg"]
    for conf in (cfg, cfg.get("kwargs", {})):
        if (
            not isinstance(conf, dict)
            or not isinstance(conf.get("wrapper", {}), dict)
            or "model" in conf
            or conf.get("_target_", "tace.models.e3nnTACE") != "tace.models.e3nnTACE"
            or conf.get("wrapper", {}).get("_target_", "tace.models.TensorModel")
            != "tace.models.TensorModel"
        ):
            raise ValueError("unsupported TACE/TECE model or wrapper")
    with default_dtype(torch.float32):
        return create_model(**params)


class _Embedding(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.embed = model.representation.node_embedding.elem_emb1
        self.width = len(model.atomic_numbers)

    def forward(self, types: torch.Tensor) -> torch.Tensor:
        return self.embed(one_hot(types, self.width).double())


class _TeceLayer(nn.Module):
    def __init__(self, net, k):
        super().__init__()
        rep = net.representation
        self.width = len(net.atomic_numbers)
        self.register_buffer("elements", rep.atomic_numbers)
        self.radial = rep.radial_basis
        self.embed = rep.edge_embedding
        self.update = rep.edge_updates[k]
        self.interact = rep.interactions[k]
        self.product = rep.products[k]
        self.so2 = type(self.interact).__name__ == "uvSO2Interaction"
        self.angular = rep.so2_angular_basis if self.so2 else rep.o3_angular_basis
        self.last = k + 1 == len(rep.interactions)
        if self.last:
            self.norm = getattr(rep, "final_norm", None)
            self.reshape = getattr(rep, "final_reshape", None)
            self.readout = net.energy_readouts[0]
            self.baseline = net.atomic_energy_layer
            self.zbl = getattr(net, "zbl", None)
            self.scale = getattr(net, "scale_shift", None)
            self.scale_zbl = net.scale_zbl

    def forward(self, types, h, edges, vectors, centers):
        attrs = one_hot(types, self.width).double()
        edge = edges.flip(0)
        # The upstream tensor model uses target minus source and a small
        # length offset in both its spherical and radial bases.
        length = vectors.square().sum(1, keepdim=True).sqrt() + 1e-9
        basis, cutoff = self.radial(length, attrs, edge, self.elements, None)
        angular = w = wi = None
        if self.so2:
            w, wi = self.angular.get_wigner(-vectors)
        else:
            angular = self.angular(-vectors / length)
        features = self.embed(h, attrs, basis, edge, cutoff)
        features = self.update(h, attrs, features, edge, cutoff)
        batch = torch.zeros_like(types)
        graph = SimpleNamespace(lmp_data=None, lmp_natoms=(h.size(0), 0))
        msg, skip = self.interact(
            h, attrs, attrs, basis, features, angular, edge, cutoff, graph, w, wi, batch
        )
        # Sender slots supply messages but never need their own products.
        n = centers.size(0)
        batch = batch[:n]
        active = attrs[:n]
        state = self.product(msg[:n], active, None if skip is None else skip[:n], batch)
        if not self.last:
            return state
        if self.norm is not None:
            state = self.reshape.inverse(self.norm(self.reshape(state)))
        energy = self.readout(state, batch)[:, 0]
        pair = 0 if self.zbl is None else self.zbl(length, attrs, edge, self.elements)[:n]
        if self.scale_zbl:
            energy = energy + pair
        if self.scale is not None:
            ptr = torch.stack((batch.new_zeros(()), torch.ones_like(batch).sum()))
            energy = self.scale(energy, active, ptr, edge, batch, batch)
        if not self.scale_zbl:
            energy = energy + pair
        return (energy + self.baseline(active)[:, 0])[:, None]


class TECE(ReceiverLayers):
    """Single-fidelity TECE. Five-layer O(3) TACE has its own dedicated adapter."""

    name = "tece"
    packages = ("tace",)
    requires_neighbors = True

    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        tile=256,
        row_batch=None,
        engine=None,
        sha256=None,
        trust_checkpoint=False,
    ):
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
        _environment()
        with model_source(
            checkpoint, self.name, sha256=sha256, trust_checkpoint=trust_checkpoint
        ) as (source, self.sha256):
            from tace.models import TensorModel, e3nnTACE
            from tace.models._e3nn.inter import CgtpInteraction, uvSO2Interaction

            model = restore(source, _construct)
            if type(model) is not TensorModel or type(model.readout_fn) is not e3nnTACE:
                raise ValueError("expected a TECE tensor model")
            net = model.readout_fn
            rep = net.representation
            self.depth = len(rep.interactions)
            if (
                "energy" not in net.target_property
                or net.num_fidelities != 1
                or net.embedding_property
                or hasattr(net, "les")
                or hasattr(rep, "uie_embedding")
                or rep.uee_embeddings is not None
                or net.use_alllayer
                or len(net.energy_readouts) != 1
                or len(rep.products) != self.depth
                or len(rep.edge_updates) != self.depth
                or type(rep.node_embedding).__name__ != "LinearNodeEmbedding"
                or type(rep.edge_embedding).__name__
                not in ("IdentityEdgeEmbedding", "LinearEdgeEmbedding", "NonLinearEdgeEmbedding")
                or any(
                    type(op).__name__
                    not in ("ElementEdgeUpdate", "Element2EdgeUpdate", "IdentityEdgeUpdate")
                    for op in rep.edge_updates
                )
                or not any(type(op) is uvSO2Interaction for op in rep.interactions)
                or any(
                    type(op) not in (CgtpInteraction, uvSO2Interaction)
                    or hasattr(op.rejector, "fused_tp")
                    for op in rep.interactions
                )
                or any(type(op).__name__ != "CgtpACE" for op in rep.products)
            ):
                raise ValueError("requires single-fidelity local TECE with a final energy head")
            numbers = [int(z) for z in model.get_torch_element().zs]
            if numbers != net.atomic_numbers.tolist() or numbers != rep.atomic_numbers.tolist():
                raise ValueError("inconsistent TECE elements")
            self.species = {z: i for i, z in enumerate(numbers)}
            self.cutoff = float(model.get_cutoff())
            self.max_neighbors = _neighbor_limit(model)
            model.reset_target_property(["energy"])
            self._prepare(model)
            self.embedding = _Embedding(net).eval()
            self.steps = [_TeceLayer(net, k).eval() for k in range(self.depth)]

    def _details(self):
        return {
            "model": MODELS.get(self.sha256, "TECE"),
            "interactions": [type(s.interact).__name__ for s in self.steps],
            "pair_repulsion": self.steps[-1].zbl is not None,
        }

    def reference(self, atoms):
        from ._native import tace_energy

        return tace_energy(self.model, atoms)


class TaceExport(ReceiverLayers):
    """Expose the TACE model's native receivers only for program capture."""

    name = "tace"
    packages = ("tace",)
    requires_neighbors = True

    def __init__(self, backend):
        if backend.convention != "native":
            raise ValueError("TACE export requires convention='native'")
        self.describe = backend.describe
        self.device, self.model = backend.device, backend.model
        self.depth, self.cutoff = backend.depth, backend.cutoff
        self.max_neighbors = backend.max_neighbors
        net = self.model.readout_fn
        self.species = {z: i for i, z in enumerate(net.atomic_numbers.tolist())}
        self.embedding = _Embedding(net).eval()
        self.steps = [_TeceLayer(net, k).eval() for k in range(self.depth)]
