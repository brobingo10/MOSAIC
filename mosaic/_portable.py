"""TorchScript bridges for portable local energy programs.

Only the exporter imports a native package. A saved program owns its type
lookup and selected head or modality. Every step advances the leading count
receivers of a center-first graph, as in the native adapter contract.
"""

import sys
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.nn.functional import one_hot


@contextmanager
def script_functions():
    """Use PyTorch operators on the ordinary dense tensors in a saved graph.

    PyG 2.8 installs process-wide wrappers for HashTensor. Scripting them
    embeds a Union[str, int] branch which fails on TorchScript reload. Never
    replace unrelated overrides and restore the exact wrappers on exit.
    """
    pyg = sys.modules.get("torch_geometric.hash_tensor")
    saved = {}
    try:
        for name in ("select", "index_select"):
            original = getattr(pyg, "_old_" + name, None)
            wrapped = getattr(pyg, "_new_" + name, None)
            if original is not None and getattr(torch, name) is wrapped:
                saved[name] = wrapped
                setattr(torch, name, original)
        yield
    finally:
        for name, wrapper in saved.items():
            setattr(torch, name, wrapper)


class Program(nn.Module):
    def __init__(self, species, embedding, steps):
        super().__init__()
        lookup = torch.full((119,), -1, dtype=torch.long)
        for z, i in species.items():
            lookup[z] = i
        self.register_buffer("lookup", lookup)
        self.embedding = embedding
        self.steps = nn.ModuleList(steps)

    def forward(self, numbers: Tensor, edges: Tensor, vectors: Tensor) -> Tensor:
        types = self.lookup[numbers]
        h = self.embedding(types)
        for step in self.steps:
            h = step(types, h, edges, vectors, len(types))
        return h.flatten()


class _MaceEmbedding(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.width = len(model.atomic_numbers)
        self.embed = model.node_embedding

    def forward(self, types: Tensor) -> Tensor:
        h = self.embed(one_hot(types, self.width).double())
        return torch.cat((h, h.new_zeros(len(h), 1)), 1)


class _Attention(nn.Module):
    """The upstream attention block annotates its tensor skip as None.

    Reuse its trained modules with an explicit sum and tensor return type.
    """

    def __init__(self, layer):
        super().__init__()
        self.up = layer.linear_up
        self.down = layer.linear_down
        self.weights = layer.conv_tp_weights
        self.tp = layer.conv_tp
        self.skip = layer.skip_linear
        self.project = layer.linear
        self.reshape = layer.reshape
        self.normalization = float(layer.avg_num_neighbors)

    def forward(
        self,
        node_attrs: Tensor,
        node_feats: Tensor,
        edge_attrs: Tensor,
        edge_feats: Tensor,
        edge_index: Tensor,
        cutoff: Tensor | None,
        first_layer: bool,
    ) -> tuple[Tensor, Tensor]:
        src, dst = edge_index[0], edge_index[1]
        scalar = self.down(node_feats)
        weights = self.weights(torch.cat((edge_feats, scalar[src], scalar[dst]), 1))
        if cutoff is not None:
            weights = weights * cutoff
        msg = self.tp(self.up(node_feats)[src], edge_attrs, weights)
        total = msg.new_zeros((len(node_feats), msg.size(1))).index_add(0, dst, msg)
        return self.reshape(self.project(total) / self.normalization), self.skip(node_feats)


class _MaceStep(nn.Module):
    def __init__(self, model, k, head):
        super().__init__()
        self.register_buffer("elements", model.atomic_numbers)
        self.head = head
        self.first = k == 0
        self.radial = model.radial_embedding
        self.angular = model.spherical_harmonics
        layer = model.interactions[k]
        self.interaction = (
            _Attention(layer)
            if type(layer).__name__ == "RealAgnosticAttResidualInteractionBlock"
            else layer
        )
        self.product = model.products[k]
        last = k == len(model.interactions) - 1
        self.pair = getattr(model, "pair_repulsion_fn", None) if self.first else None
        self.scale = getattr(model, "scale_shift", None) if last else None
        self.baseline = model.atomic_energies_fn if last else None
        self.readout = (
            model.readouts[k] if len(model.readouts) > 1 else model.readouts[0] if last else None
        )

    def forward(self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor, count: int) -> Tensor:
        attrs = one_hot(types, len(self.elements)).double()
        heads = torch.full_like(types[:count], self.head)
        edges = edge.flip(0)
        lengths = torch.linalg.vector_norm(r, dim=1, keepdim=True)
        radial, cutoff = self.radial(lengths, attrs, edges, self.elements)
        messages, skip = self.interaction(
            node_attrs=attrs,
            node_feats=h[:, :-1],
            edge_attrs=self.angular(-r),
            edge_feats=radial,
            edge_index=edges,
            cutoff=cutoff,
            first_layer=self.first,
        )
        x = self.product(
            node_feats=messages[:count],
            sc=None if skip is None else skip[:count],
            node_attrs=attrs[:count],
        )
        e = h[:count, -1]
        if self.pair is not None:
            e = e + self.pair(lengths, attrs, edges, self.elements)[:count]
        if self.readout is not None:
            e = e + self.readout(x, heads)[:, self.head]
        if self.scale is not None:
            e = self.scale(e, heads)
        if self.baseline is not None:
            return (e + self.baseline(attrs[:count])[:, self.head])[:, None]
        return torch.cat((x, e[:, None]), dim=1)


class _SevenEmbedding(nn.Module):
    def __init__(self, model, modal):
        super().__init__()
        self.width = model.onehot_idx_to_onehot.num_classes
        self.embed = model.onehot_to_feature_x
        self.modal = model.modal_map[modal] if modal is not None else -1
        self.nmodal = len(model.modal_map or {})

    def forward(self, types: Tensor) -> Tensor:
        data = {"x": one_hot(types, self.width).double()}
        if self.modal >= 0:
            idx = torch.tensor(self.modal, dtype=torch.long, device=types.device)
            data["modal_type"] = idx
            data["modal_attr"] = one_hot(idx, self.nmodal).double()
        return self.embed(data)["x"]


class _SevenStep(nn.Module):
    def __init__(self, backend, k):
        super().__init__()
        m = backend.model
        self.width = m.onehot_idx_to_onehot.num_classes
        self.modal = m.modal_map[backend.modal] if backend.modal is not None else -1
        self.nmodal = len(m.modal_map or {})
        self.block = nn.ModuleList([m.edge_embedding, *backend.blocks[k][:-1]])
        self.gate = backend.blocks[k][-1]
        self.last = k + 1 == backend.depth
        self.output = nn.ModuleList(
            [*backend.readout, m.rescale_atomic_energy] if self.last else []
        )

    def _data(self, types: Tensor, h: Tensor) -> dict[str, Tensor]:
        data = {"x": h, "node_attr": one_hot(types, self.width).double(), "atom_type": types}
        if self.modal >= 0:
            idx = torch.tensor(self.modal, dtype=torch.long, device=types.device)
            data["modal_type"] = idx
            data["modal_attr"] = one_hot(idx, self.nmodal).double()
        return data

    def pre(
        self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        data = self._data(types, h)
        data["edge_index"] = edge
        data["edge_vec"] = r
        for module in self.block:
            data = module(data)
        return data["x"], None

    def finish(self, types: Tensor, z: Tensor, old: Tensor) -> Tensor:
        data = self.gate(self._data(types, z))
        for module in self.output:
            data = module(data)
        if self.last:
            return data["atomic_energy"].reshape(len(types), 1)
        return data["x"]

    def forward(self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor, count: int) -> Tensor:
        z, _ = self.pre(types, h, edge, r)
        return self.finish(types[:count], z[:count], h[:count])


class _NQEmbedding(nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.embed = embed

    def forward(self, types: Tensor) -> Tensor:
        if self.embed is None:
            return types[:, None].double()
        return self.embed({"atom_types": types})["node_features"]


class _NQStep(nn.Module):
    def __init__(self, backend, k):
        super().__init__()
        self.embed = backend.embed
        self.last = k + 1 == backend.depth
        tail = backend.readout if self.last else []
        self.block = nn.ModuleList([*backend.edges, backend.layers[k], *tail])

    def forward(self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor, count: int) -> Tensor:
        data = {"atom_types": types, "edge_index": edge, "edge_vectors": r}
        if self.embed is not None:
            data["node_attrs"] = self.embed({"atom_types": types})["node_attrs"]
            data["node_features"] = h
        for module in self.block:
            data = module(data)
        if self.last:
            return data["atomic_energy"][:count].reshape(count, 1)
        return data["node_features"][:count]


class _NQConvolution(nn.Module):
    def __init__(self, backend, k):
        super().__init__()
        from .nequip import _name

        self.embed = backend.embed
        self.last = k + 1 == backend.depth
        self.basis = nn.ModuleList(backend.edges)
        layer = backend.layers[k]
        self.conv = layer.conv
        self.gate = layer.equivariant_nonlin
        self.resnet = layer.resnet
        modules = list(backend.readout) if self.last else []
        self.pair = modules.pop() if modules and _name(modules[-1]) == "ZBL" else None
        self.output = nn.ModuleList(modules)

    def pre(
        self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        data = {
            "atom_types": types,
            "edge_index": edge,
            "edge_vectors": r,
            "node_features": h,
            "node_attrs": self.embed({"atom_types": types})["node_attrs"],
        }
        for module in self.basis:
            data = module(data)
        data = self.conv(data)
        z = data["node_features"]
        if self.pair is not None:
            data["atomic_energy"] = h.new_zeros(len(h), 1)
            return z, self.pair(data)["atomic_energy"].reshape(len(h), 1)
        return z, None

    def finish(self, types: Tensor, z: Tensor, old: Tensor) -> Tensor:
        h = self.gate(z)
        if self.resnet:
            h = h + old
        if not self.last:
            return h
        data = {"atom_types": types, "node_features": h}
        for module in self.output:
            data = module(data)
        return data["atomic_energy"].reshape(len(types), 1)

    def forward(self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor, count: int) -> Tensor:
        z, pair = self.pre(types, h, edge, r)
        y = self.finish(types[:count], z[:count], h[:count])
        return y if pair is None else y + pair[:count]


class _SchNetStep(nn.Module):
    def __init__(self, model, k):
        super().__init__()
        self.expansion = model.distance_expansion
        block = model.interactions[k]
        self.filters = block.conv.nn
        self.sender = block.conv.lin1
        self.receiver = block.conv.lin2
        self.cutoff = float(block.conv.cutoff)
        self.act = block.act
        self.linear = block.lin
        last = k == len(model.interactions) - 1
        self.readout = nn.Sequential(model.lin1, model.act, model.lin2) if last else None
        self.atomref = model.atomref
        normalize = model.std is not None and model.mean is not None
        self.std = float(model.std) if normalize else 1.0
        self.mean = float(model.mean) if normalize else 0.0
        self.scale = float(model.scale) if model.scale is not None else 1.0

    def pre(
        self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        lengths = torch.linalg.vector_norm(r, dim=1)
        # PyG CFConv closes over a Python PI constant. Apply its additive
        # filtered message explicitly so the scripted program needs only torch.
        window = 0.5 * (torch.cos(lengths * torch.pi / self.cutoff) + 1.0)
        weights = self.filters(self.expansion(lengths)) * window[:, None]
        messages = self.sender(h)[edge[1]] * weights
        total = h.new_zeros((len(h), messages.size(1))).index_add(0, edge[0], messages)
        return self.receiver(total), None

    def finish(self, types: Tensor, z: Tensor, old: Tensor) -> Tensor:
        x = old + self.linear(self.act(z))
        if self.readout is None:
            return x
        e = self.readout(x) * self.std + self.mean
        if self.atomref is not None:
            e = e + self.atomref(types)
        return e * self.scale

    def forward(self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor, count: int) -> Tensor:
        z, _ = self.pre(types, h, edge, r)
        return self.finish(types[:count], z[:count], h[:count])


def affine_steps(backend):
    """The native edge engine and the portable graph use the same layer partition."""
    if backend.name == "nequip":
        return [_NQConvolution(backend, k) for k in range(backend.depth)]
    if backend.name == "sevennet":
        return [_SevenStep(backend, k) for k in range(backend.depth)]
    if backend.name == "schnet":
        return [_SchNetStep(backend.model, k) for k in range(backend.depth)]
    raise ValueError("unavailable affine step adapter")


class _TracedStep(nn.Module):
    """Pass the receiver prefix as a tensor with a runtime length to a traced layer."""

    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, types: Tensor, h: Tensor, edge: Tensor, r: Tensor, count: int) -> Tensor:
        return self.body(types, h, edge, r, types[:count])


def _capture(module, inputs):
    # The upstream scatter utilities construct zeros on x.device. Tracing
    # on CPU records that device as a literal. Use the type tensor's runtime
    # device, including for scatter buffers in nested traced submodules.
    traced = torch.jit.trace(module, inputs, check_trace=False)
    graph = traced.graph
    torch._C._jit_pass_inline(graph)
    types = list(graph.inputs())[1]
    for node in list(graph.nodes()):
        if node.kind() == "prim::Constant" and str(node.output().type()) == "Device":
            if str(node.output().toIValue()) != "cpu":
                raise ValueError("expected only CPU allocations during capture")
            device = graph.create("prim::device", [types])
            device.insertBefore(node)
            node.output().replaceAllUsesWith(device.output().setType(node.output().type()))
            node.destroy()
    graph.lint()
    return traced


def _capture_program(backend):
    """Trace only known tensor kernels with static architectural branches.

    The embedding, each receiver body and the scriptable outer loop remain
    distinct. The exporter tests the reloaded program at two other sizes.
    """
    if torch.__version__.split("+")[0] != "2.10.0":
        raise ValueError("receiver capture requires torch 2.10.0")
    types = torch.arange(4) % len(backend.species)
    edges = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3], [1, 3, 0, 2, 1, 3, 2, 0]])
    phase = torch.arange(24).double().reshape(-1, 3)
    unit = torch.nn.functional.normalize(torch.sin(phase * 1.63), dim=1)
    lengths = torch.linspace(0.3, 0.84, edges.size(1)) * backend.cutoff
    r = unit * lengths[:, None]
    embedding = _capture(backend.embedding, (types,))
    h = backend.embedding(types)
    steps = []
    for layer in backend.steps:
        args = (types, h, edges, r, types.clone())
        step = _TracedStep(_capture(layer, args))
        h = layer(*args)
        # The projected and grouped engines need only a prefix of the
        # receiver rows. Check the captured size and incoming-edge mask
        # independently of the variable-size tests of the entire program.
        active = step(types, args[1], edges[:, :4], r[:4], 2)
        if active.shape != h[:2].shape or not torch.allclose(active, h[:2], rtol=1e-12, atol=1e-10):
            raise ValueError("receiver capture changed the active site outputs")
        steps.append(step)
    return torch.jit.script(Program(backend.species, embedding, steps).eval())


@script_functions()
def program(backend):
    """Assemble a scriptable, dynamically sized embedding and receiver steps."""
    from copy import deepcopy

    m, layers = backend.model, range(backend.depth)
    if backend.name in ("tace", "tece", "prophet"):
        return _capture_program(backend)
    if backend.name == "mattersim":
        from .mattersim import _MatterEnergy

        return torch.jit.script(_MatterEnergy(deepcopy(m)).cpu().eval())
    if backend.name == "chgnet":
        from ._portable_bonds import bond_program

        return bond_program(m)
    if backend.name == "mace":
        embedding = _MaceEmbedding(m)
        steps = [_MaceStep(m, k, backend.head_index) for k in layers]
    elif backend.name == "nequip":
        embedding = _NQEmbedding(backend.embed)
        steps = affine_steps(backend) if backend.affine else [_NQStep(backend, k) for k in layers]
    elif backend.name == "sevennet":
        embedding = _SevenEmbedding(m, backend.modal)
        steps = affine_steps(backend)
    elif backend.name == "schnet":
        embedding = m.embedding
        steps = affine_steps(backend)
    else:
        raise ValueError(f"portable layer export unavailable for {backend.name}")
    result = deepcopy(Program(backend.species, embedding, steps)).cpu().eval()
    if backend.name == "mace":
        from .mace import _e3nn_gate

        for step in result.steps:
            layer = step.interaction
            if type(getattr(layer, "equivariant_nonlin", None)).__name__ == "GatedEquivariantBlock":
                # The native gate exposes unscriptable Irreps properties.
                # The original e3nn gate has the same multiplicity layout.
                layer.equivariant_nonlin = _e3nn_gate(layer).eval().double()
    if backend.name in ("mace", "nequip", "sevennet"):
        from e3nn.util.jit import compile

        result = compile(result)
    return torch.jit.script(result)
