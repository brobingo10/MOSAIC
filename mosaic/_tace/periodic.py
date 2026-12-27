"""Primitive energy and adjoints, adapted from the supplied 98_publish TaceLayers."""

import torch


def _name(obj):
    return type(obj).__name__


def _length(r):
    # Matches TensorModel.prepare_graph including its radial safeguard.
    return (r * r).sum(dim=-1, keepdim=True).sqrt() + 1.0e-9


def check_representation(model):
    """Receiver replay requires local, elemental edges and all five descriptors."""
    net = model.readout_fn
    rep = net.representation
    if (
        net.training
        or model.get_target_property() != ["energy"]
        or model.lmp
        or net.use_alllayer
        or rep.use_so2
        or not rep.use_o3
        or rep.use_dens
        or net.embedding_property
        or hasattr(net, "les")
        or hasattr(net, "uie_readout")
        or hasattr(net, "dens_noise_readouts")
        or hasattr(rep, "uie_embedding")
        or rep.uee_embeddings is not None
        or rep.radial_basis.use_dydynamic_cutoff
        or _name(rep.node_embedding) != "LinearNodeEmbedding"
        or _name(rep.edge_embedding) != "NonLinearEdgeEmbedding"
        or not all(_name(p) == "CgtpACE" for p in rep.products)
        or not all(_name(i) == "CgtpInteraction" for i in rep.interactions)
        or not all(_name(u) == "Element2EdgeUpdate" for u in rep.edge_updates)
        or not 5
        == rep.num_layers
        == len(rep.interactions)
        == len(rep.products)
        == len(rep.edge_updates)
    ):
        raise ValueError("unsupported TACE representation or training state")


class TaceLayers:
    """Factor an energy-only TACE model into local receiver operations.

    The first input is purely elemental. The last layer includes the readout and ZBL.
    """

    def __init__(self, model, b, volume):
        self.net = net = model.model.readout_fn
        self.rep = rep = net.representation
        check_representation(model.model)
        # PyG exposes node_attrs() as a method as well as a tensor key.
        self.attrs = b["node_attrs"].detach()
        self.graph = graph = model.model.prepare_graph(b)
        if graph.dcutoff is not None or graph.edge_vector.dtype != torch.float64:
            raise ValueError("requires the fixed FP64 graph")
        r = graph.edge_vector.detach().requires_grad_()
        output = net(b, graph._replace(edge_vector=r, edge_length=_length(r)))
        energy = output["energy"].sum()
        descriptors = output["descriptors"][:-1]
        gradients = torch.autograd.grad(energy, (*descriptors, r))
        with torch.no_grad():
            h0 = rep.node_embedding(self.attrs, None, None, None, None, None, None)
        self.features = [h0] + [d.detach() for d in descriptors]
        self.node_energy = output["node_energy"].detach()
        self.adjoints = [v.detach() for v in gradients[:-1]] + [torch.ones_like(self.node_energy)]
        self.vectors = r.detach()
        self.energy = energy.item()
        self.forces = torch.zeros_like(b["positions"])
        self.forces.index_add_(0, b["edge_index"][0], gradients[-1])
        self.forces.index_add_(0, b["edge_index"][1], gradients[-1], alpha=-1)
        self.stress = gradients[-1].T @ self.vectors / volume
