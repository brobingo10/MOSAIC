"""Periodic continuation of additive PyTorch Geometric SchNet models."""

from copy import copy

import torch

from ._trained import TrainedBackend, default_dtype, model_source
from ._weights import restore


def _from_config(config, state):
    from torch_geometric.nn.models import SchNet

    if "cutoff" not in config:
        raise ValueError("SchNet requires the trained cutoff in the constructor config")
    for key, value in state.items():
        if key.split(".")[-1] == "initial_atomref":
            if config.get("atomref") is not None and not torch.equal(
                torch.as_tensor(config["atomref"], dtype=value.dtype), value
            ):
                raise ValueError("conflicting SchNet atom references")
            config["atomref"] = value
    offsets = [v for k, v in state.items() if k.endswith("distance_expansion.offset")]
    if len(offsets) != 1 or offsets[0].ndim != 1 or len(offsets[0]) < 2:
        raise ValueError("expected one SchNet Gaussian offset vector")
    offsets = offsets[0]
    # GaussianSmearing stores its coefficient as a Python float computed
    # from the initial offsets. Recreate it at the training precision.
    # A fitted model may have been promoted with .double() before saving.
    # Match the actual grid, independent of its current storage dtype.
    scale = config.pop("scale", None)
    for dtype in (torch.float64, torch.float32):
        grid = torch.linspace(0.0, config["cutoff"], len(offsets), dtype=dtype)
        if torch.equal(grid, offsets):
            break
    else:
        raise ValueError("inconsistent SchNet Gaussian offsets or cutoff")
    with default_dtype(dtype):
        model = SchNet(**config)
    model.scale = None if scale is None else float(scale)
    return model


class SchNet(TrainedBackend):
    """PyG SchNet with additive energy readout and an uncapped radius graph."""

    name = "schnet"
    packages = ("torch-geometric",)
    dependencies = ()
    affine = True
    field_program = "schnet"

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
        from torch_geometric.nn.aggr import SumAggregation
        from torch_geometric.nn.models import schnet

        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
        with model_source(
            checkpoint, self.name, sha256=sha256, trust_checkpoint=trust_checkpoint
        ) as (source, self.sha256):
            net = restore(source, _from_config)
        if (
            type(net) is not schnet.SchNet
            or net.dipole
            or type(net.readout) is not SumAggregation
            or type(net.interaction_graph) is not schnet.RadiusInteractionGraph
            or net.interaction_graph.cutoff != net.cutoff
            or len(net.interactions) != net.num_interactions
            or any(
                type(layer) is not schnet.InteractionBlock
                or type(layer.conv) is not schnet.CFConv
                or layer.conv.cutoff != net.cutoff
                for layer in net.interactions
            )
        ):
            raise ValueError("requires a native additive SchNet energy with a radius graph")
        self.depth = len(net.interactions)
        self.cutoff = float(net.cutoff)
        self.species = {z: z for z in range(1, net.embedding.num_embeddings)}
        self.max_neighbors = net.interaction_graph.max_num_neighbors
        self._prepare(net)

    def _support(self, crystal):
        support, gap = super()._support(crystal)
        if support.degree > self.max_neighbors:
            raise ValueError("SchNet max_num_neighbors would truncate the periodic radius graph")
        return support, gap

    def _inputs(self, types):
        m = self.model

        def step(k, sites, state, vectors, edges, count):
            lengths = torch.linalg.vector_norm(vectors, dim=1)
            radial = m.distance_expansion(lengths)
            h = state + m.interactions[k - 1](state, edges.flip(0), lengths, radial)
            if k < self.depth:
                return h[:count]
            e = m.lin2(m.act(m.lin1(h[:count])))
            if m.mean is not None and m.std is not None:
                e = e * m.std + m.mean
            if m.atomref is not None:
                e = e + m.atomref(types[sites][:count])
            return e if m.scale is None else e * m.scale

        return m.embedding(types), step

    def _details(self):
        return {
            "model": "SchNet",
            "readout": "sum",
            "max_num_neighbors": self.max_neighbors,
            "periodic_graph": "all images within cutoff",
        }

    def reference(self, atoms):
        """Use the complete PyG forward, supplying the periodic ASE radius graph."""
        from ._native import periodic_edges

        with default_dtype(torch.float64):
            x, numbers, edge, vectors = periodic_edges(atoms, self.cutoff, self.device)

            class Periodic(torch.nn.Module):
                def forward(self, pos, batch):
                    return edge.flip(0), vectors.norm(dim=1)

            net = copy(self.model)
            net._modules = net._modules.copy()
            net.interaction_graph = Periodic()
            return net(numbers, x).sum(), x
