"""Native operator contracts for the optimized receiver decompositions.

The adapters validate the energy sequence, graph, species and reduction.
Here we check the submodules whose algebra or locality the fast paths use.
These checks run once, before recording the immutable model signature.
"""

import math

import torch

from . import Unsupported
from .angular import fixed_tail


def _origin(op):
    # NequIP archives import private copies of both NequIP and e3nn.
    origin = type(op).__module__
    return origin.partition(".")[2] if origin.startswith("<torch_package_") else origin


def _native(op, prefix, *names):
    if type(op).__name__ not in names or not _origin(op).startswith(prefix + "."):
        raise Unsupported(
            f"unsupported {prefix} operator {type(op).__name__}, expected {' or '.join(names)}"
        )


def _local(model, *packages):
    """Reject unknown row mixing, including batch reductions in custom heads."""
    nn = torch.nn
    local = (
        nn.ModuleList,
        nn.ParameterList,
        nn.Sequential,
        nn.ModuleDict,
        nn.Linear,
        nn.Identity,
        nn.Embedding,
        nn.Dropout,
        nn.LayerNorm,
        nn.SiLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.Softplus,
        nn.ReLU,
        nn.GELU,
        nn.ELU,
        nn.LeakyReLU,
        nn.Softsign,
    )
    for module in model.modules():
        if isinstance(module, (torch.fx.GraphModule, torch.jit.ScriptModule)):
            # Native e3nn tensor products contain compiled subgraphs.
            continue
        if "forward" in vars(module):
            raise Unsupported(f"custom forward on {type(module).__name__}")
        if type(module) is nn.LayerNorm and len(module.normalized_shape) != 1:
            raise Unsupported("only feature-wise LayerNorm is supported")
        if type(module) not in local and not _origin(module).startswith(packages):
            raise Unsupported(f"unrecognized local operator {type(module).__name__}")


def _nequip(net):
    if net.embed is None:
        raise Unsupported("requires eager NequIP convolution layers")
    _local(net.model, "nequip.nn.", "e3nn.")
    _native(net.edges[0].sh, "e3nn.o3", "SphericalHarmonics")
    for layer in net.layers:
        conv = layer.conv
        for op in (conv.linear_1, conv.linear_2):
            _native(op, "e3nn.o3", "Linear")
        _native(conv.tp_scatter.tp, "e3nn.o3", "TensorProduct")
        _native(conv.edge_mlp, "nequip.nn", "ScalarMLPFunction")
        if conv.sc is not None:
            _native(conv.sc, "e3nn.o3", "FullyConnectedTensorProduct")
        norm = getattr(conv, "avg_num_neighbors_norm", None)
        if norm is not None:
            _native(norm, "nequip.nn", "AvgNumNeighborsNorm")
            if (
                norm.in_field != "node_features"
                or norm.out_field != "node_features"
                or norm.norm_const.shape != (1 if norm.norm_shortcut else net.embed.num_types, 1)
            ):
                raise Unsupported("requires scalar NequIP normalization per sender type")
        elif not hasattr(conv, "scatter_norm_factor"):
            raise Unsupported("unknown NequIP normalization")
        _native(layer.equivariant_nonlin, "e3nn.nn", "Gate", "Activation")
    if any(ir.l for _, ir in layer.equivariant_nonlin.irreps_out):
        raise Unsupported("expected scalar NequIP readout features")


def _sevennet(net):
    _local(net.model, "sevenn.nn.", "e3nn.")
    embedding = net.model.edge_embedding
    _native(embedding, "sevenn.nn", "EdgeEmbedding")
    _native(embedding.basis_function, "sevenn.nn", "BesselBasis")
    _native(embedding.cutoff_function, "sevenn.nn", "XPLORCutoff", "PolynomialCutoff")
    _native(embedding.spherical, "sevenn.nn", "SphericalEncoding")
    _native(embedding.spherical.sph, "e3nn.o3", "SphericalHarmonics")
    _native(
        net.model.rescale_atomic_energy,
        "sevenn.nn",
        "Rescale",
        "SpeciesWiseRescale",
        "ModalWiseRescale",
    )
    for step, block in zip(net._message_steps(), net.blocks, strict=True):
        intro, up, conv, down, _, gate = block
        for op in (up, down):
            _native(op.linear, "e3nn.o3", "Linear")
            fixed_tail(op, step.modal, step.nmodal)
        if hasattr(intro, "fc_tensor_product"):
            _native(intro.fc_tensor_product, "e3nn.o3", "FullyConnectedTensorProduct")
            if intro.key_operand != "node_attr":
                raise Unsupported("SevenNet skip needs fixed elemental attributes")
        else:
            _native(intro.linear, "e3nn.o3", "Linear")
        if (
            conv.is_parallel
            or conv.denominator.numel() != 1
            or not (math.isfinite(denominator := float(conv.denominator)) and denominator != 0)
        ):
            raise Unsupported(
                "requires local SevenNet convolution and nonzero scalar normalization"
            )
        _native(gate.gate, "e3nn.nn", "Gate")
    if any(ir.l for _, ir in gate.gate.irreps_out):
        raise Unsupported("expected scalar SevenNet readout features")


def _fields(net):
    model = net.model
    if net.name == "chgnet":
        _local(model, "chgnet.model.", "chgnet.graph.")
        radial = model.bond_basis_expansion
        angle = model.angle_basis_expansion
        _native(radial, "chgnet.model", "BondEncoder")
        _native(angle, "chgnet.model", "AngleEncoder")
        _native(angle.fourier_expansion, "chgnet.model", "Fourier")
        for basis in (radial.rbf_expansion_ag, radial.rbf_expansion_bg):
            _native(basis, "chgnet.model", "RadialBessel")
        for layers, kind in (
            (model.atom_conv_layers, "AtomConv"),
            (model.bond_conv_layers, "BondConv"),
            (model.angle_layers, "AngleUpdate"),
        ):
            for layer in layers:
                if layer is not None:
                    _native(layer, "chgnet.model", kind)
    else:
        base = "mattersim.forcefield.m3gnet"
        _local(model, base + ".")
        _native(model.rbf, base, "SmoothBesselBasis")
        _native(model.sbf, base, "SphericalBasisLayer")
        for layer in model.graph_conv:
            _native(layer.three_body, base, "ThreeDInteraction")


def inspect_native(net):
    """Disable decompositions whose assumptions the native graph cannot prove."""
    if net.name == "nequip" and isinstance(net.model, torch.jit.ScriptModule):
        # Preserve the original scripted adapter's edge engine. The eager
        # angular and CUDA paths require inspectable instructions.
        net._operator_limit = "requires eager NequIP convolution layers"
        return
    try:
        if net.name in ("nequip", "sevennet"):
            if not net.affine:
                raise Unsupported("requires affine center-first receiver steps")
            (_nequip if net.name == "nequip" else _sevennet)(net)
        elif net.name in ("mattersim", "chgnet"):
            _fields(net)
        elif net.name == "mace":
            _local(net.model, "mace.modules.", "e3nn.")
            _native(net.model.spherical_harmonics, "e3nn.o3", "SphericalHarmonics")
    except (Unsupported, AttributeError) as exc:
        net._operator_limit = str(exc)
        # Automatic fallback must also avoid the older edge/field
        # decomposition if the same endpoint assumption failed.
        net.affine = False
        net.field_program = None
