"""Native MACE energy layers on independent receiver and sender image slots."""

import math
import os
from importlib.metadata import version

import torch

from ._mace_script import HeadSelectionError
from ._trained import TrainedBackend
from ._weights import model_source, restore
from .checkpoints import OMAT_MEDIUM, _CheckpointError


def _legacy_buffers(expected, state, conversion):
    """Migrate redundant metadata in older e3nn MACE states, never fitted tensors."""
    # Older models stored polynomial exponents as floats. Require both
    # the configured value and lossless conversion to the native integer.
    for name in ("radial_embedding.cutoff_fn.p", "pair_repulsion_fn.p"):
        if name in state and name in expected and state[name].is_floating_point():
            if not torch.equal(state[name], expected[name]):
                raise ValueError(f"inconsistent legacy MACE exponent {name}")
            state[name] = expected[name]
            conversion["integer_exponents"] = True
    redundant = {
        "pair_repulsion_fn.r_max": "r_max",
        "pair_repulsion_fn.cutoff.r_max": "r_max",
        "pair_repulsion_fn.cutoff.p": "pair_repulsion_fn.p",
    }
    if redundant.keys() <= state.keys():
        for key, other in redundant.items():
            if other not in state or not torch.equal(state[key], state[other]):
                raise ValueError(f"inconsistent legacy MACE buffer {key}")
            del state[key]
        conversion["redundant_zbl_buffers"] = True
    # These are constructor flags for structurally empty contractions.
    # Only upgrade the earlier layout with a complete set of active terms.
    flags = {k for k in expected if ".symmetric_contractions." in k and k.endswith("_zeroed")}
    if flags and flags.isdisjoint(state) and not any(bool(expected[k]) for k in flags):
        state.update((k, expected[k]) for k in flags)
        conversion["contraction_flags"] = "all active"
    # Before avg_num_neighbors became a buffer, state_dict did not include
    # it. Only a matching template or explicit per-layer values can supply
    # this information. A partially missing set is a damaged state.
    norms = [k for k in expected if k.endswith(".avg_num_neighbors")]
    if norms and state.keys().isdisjoint(norms):
        if "template_state_sha256" not in conversion and "neighbor_config" not in conversion:
            raise _CheckpointError(
                "architecture_required",
                "These MACE weights omit the layer normalizations. Supply an explicit "
                "avg_num_neighbors list in layer order or the matching original template.",
            )
        state.update((key, expected[key]) for key in norms)
        conversion["neighbor_values"] = [float(state[k]) for k in norms]
    return state


def _e3nn_gate(layer):
    """Equivalent e3nn gate for a native nonlinear MACE interaction."""
    from e3nn import nn, o3

    scalar = o3.Irreps([(m, ir) for m, ir in layer.irreps_out if ir.l == 0])
    gated = o3.Irreps([(m, ir) for m, ir in layer.irreps_out if ir.l > 0])
    gates = o3.Irreps([(m, "0e") for m, _ in gated])
    return nn.Gate(
        scalar,
        [torch.nn.functional.silu] * len(scalar),
        gates,
        [torch.nn.functional.sigmoid] * len(gates),
        gated,
    )


def _from_config(config, state, conversion=None):
    """Restore native constructor types, including MACE's compiled JSON dialect."""
    import ast
    import re

    import numpy as np
    from e3nn import o3
    from mace import modules

    from ._trained import default_dtype

    if conversion is None:
        conversion = {}
    cls = config.pop("model_class", None)
    scaled = "atomic_inter_scale" in config
    expected = "ScaleShiftMACE" if scaled else "MACE"
    if cls is not None and cls != expected:
        raise ValueError("inconsistent or unsupported MACE model class")
    for name, value in config.items():
        if not isinstance(value, str):
            continue
        if name in ("interaction_cls", "interaction_cls_first", "readout_cls"):
            # No import-by-name or eval of checkpoint-supplied strings.
            key = value.removeprefix("<class 'mace.modules.blocks.").removesuffix("'>")
            choices = {
                layer.__name__: layer
                for layer in (
                    modules.RealAgnosticInteractionBlock,
                    modules.RealAgnosticResidualInteractionBlock,
                    modules.RealAgnosticDensityInteractionBlock,
                    modules.RealAgnosticDensityResidualInteractionBlock,
                    modules.RealAgnosticAttResidualInteractionBlock,
                    modules.RealAgnosticResidualNonLinearInteractionBlock,
                    modules.LinearReadoutBlock,
                    modules.NonLinearReadoutBlock,
                    modules.NonLinearBiasReadoutBlock,
                )
            }
            if key not in choices:
                raise ValueError(f"unsupported MACE {name} {value}")
            config[name] = choices[key]
        elif value == "None":
            config[name] = None
        elif name == "gate":
            key = re.sub(r"^<function (\w+) at 0x[0-9a-fA-F]+>$", r"\1", value)
            functions = {"silu": torch.nn.functional.silu, "tanh": torch.tanh, "abs": torch.abs}
            if key not in functions:
                raise ValueError(f"unsupported MACE gate {key}")
            config[name] = functions[key]
        elif name in ("hidden_irreps", "MLP_irreps", "edge_irreps"):
            config[name] = o3.Irreps(value)
        elif name not in ("radial_type", "distance_transform"):
            try:
                config[name] = ast.literal_eval(value)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"invalid MACE configuration for {name}") from exc
    if any(config.get(key) for key in ("cueq_config", "oeq_config", "embedding_specs")):
        raise ValueError("MACE reconstruction requires native e3nn without extra inputs")
    required = {
        "atomic_energies",
        "atomic_numbers",
        "r_max",
        "num_interactions",
        "num_elements",
        "hidden_irreps",
        "MLP_irreps",
        "interaction_cls_first",
        "interaction_cls",
        "avg_num_neighbors",
        "num_bessel",
        "num_polynomial_cutoff",
        "max_ell",
        "gate",
        "correlation",
    }
    if missing := required - config.keys():
        raise _CheckpointError(
            "architecture_required", f"Incomplete MACE constructor. Missing {sorted(missing)}."
        )
    neighbors = config["avg_num_neighbors"]
    per_layer = isinstance(neighbors, (tuple, list))
    if per_layer:
        if (
            not neighbors
            or len(neighbors) != config["num_interactions"]
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in neighbors)
            or any(k.endswith(".avg_num_neighbors") for k in state)
        ):
            raise ValueError(
                "expected one positive normalization per layer only for legacy weights"
            )
        config["avg_num_neighbors"] = neighbors[0]
        conversion["neighbor_config"] = "per-layer"
    config["atomic_energies"] = np.asarray(config["atomic_energies"])
    config["atomic_numbers"] = list(map(int, config["atomic_numbers"]))
    dtype = next(v.dtype for v in state.values() if v.is_floating_point())
    # The upstream exporter reads the *first* interaction's radial MLP.
    # Attention has fixed 256-wide layers independent of the constructor.
    # In a mixed stack the following RadialMLP stores each Linear explicitly.
    if (
        config["interaction_cls_first"] is modules.RealAgnosticAttResidualInteractionBlock
        and config["interaction_cls"] is modules.RealAgnosticResidualNonLinearInteractionBlock
        and config.get("radial_MLP") == [256, 256, 256]
    ):
        matrices = []
        for key, weight in state.items():
            match = re.search(r"(?:^|\.)interactions\.1\.conv_tp_weights\.net\.(\d+)\.weight$", key)
            if match and weight.ndim == 2:
                matrices.append((int(match[1]), weight.shape[0]))
        if len(matrices) > 1:
            config["radial_MLP"] = [width for _, width in sorted(matrices)[:-1]]
            conversion["radial_MLP"] = config["radial_MLP"]
    with default_dtype(dtype):
        constructor = modules.ScaleShiftMACE if scaled else modules.MACE
        model = constructor(**config)
        # MACE records the requested reduced basis even on installations
        # where it was unavailable. The actual U matrices fix the layout.
        if config.get("use_reduced_cg") and any(
            tensor.shape != other.shape
            for key, tensor in model.named_buffers()
            if ".U_matrix_" in key
            for name, other in state.items()
            if name.endswith(key)
        ):
            config["use_reduced_cg"] = False
            model = constructor(**config)
            conversion["use_reduced_cg"] = False
        for i, layer in enumerate(model.interactions):
            if per_layer:
                layer.avg_num_neighbors = torch.tensor(neighbors[i], dtype=torch.float64)
            # Older nonlinear interactions used e3nn.Gate. Retain its
            # exact implementation and all saved tensor-product buffers.
            key = f"interactions.{i}.equivariant_nonlin.mul.output_mask"
            if type(layer) is modules.RealAgnosticResidualNonLinearInteractionBlock and any(
                name.endswith(key) for name in state
            ):
                layer.equivariant_nonlin = _e3nn_gate(layer)
                conversion.setdefault("e3nn_gate_layers", []).append(i)
        return model


def _load(checkpoint, sha256, trust_checkpoint):
    with model_source(checkpoint, "mace", sha256=sha256, trust_checkpoint=trust_checkpoint) as (
        source,
        digest,
    ):
        if version("mace-torch") != "0.3.17" or version("e3nn") != "0.4.4":
            raise ValueError("requires mace-torch 0.3.17 and e3nn 0.4.4 in the MACE environment")
        # MACE sets this process-wide variable on import.
        key = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
        original = os.environ.get(key)
        try:
            from mace import modules

            def construct(config, state):
                return _from_config(config, state, source.conversion)

            model = restore(source, construct, migrate=_legacy_buffers)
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
    for i, layer in enumerate(model.interactions):
        value = getattr(layer, "avg_num_neighbors", None)
        if (
            not isinstance(value, torch.Tensor)
            or value.numel() != 1
            or not torch.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"invalid MACE normalization interactions.{i}.avg_num_neighbors")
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
    mace_fast=True requests the two-stage MACE product response when eligible.
    Other valid inputs retain the generic engine, including its row_batch.
    """

    name = "mace"
    packages = ("mace-torch",)
    center_first = False
    product_layout = "native"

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
        engine=None,
        mace_fast=False,
    ):
        if type(mace_fast) is not bool:
            raise ValueError("mace_fast must be a boolean")
        if mace_fast and engine not in (None, "auto"):
            raise ValueError("mace_fast conflicts with an explicit derivative engine")
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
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
            raise HeadSelectionError(heads)
        self.head = head
        self.head_index = heads.index(head)
        self.cutoff = float(model.r_max)
        self.depth = len(model.interactions)
        self.species = {z: i for i, z in enumerate(model.atomic_numbers.tolist())}
        if len(self.species) != len(model.atomic_numbers):
            raise ValueError("duplicate MACE atomic numbers")
        self.mace_fast = mace_fast
        self._prepare(model)

    def _step(self, attrs, heads, k, sites, state, vectors, edges, count):
        """Advance the leading receivers, carrying earlier readouts locally."""
        model = self.model
        species = attrs[sites]
        edges = edges.flip(0)
        heads = heads[:count]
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
            node_feats=messages[:count],
            sc=None if skip is None else skip[:count],
            node_attrs=species[:count],
        )
        energy = state[:count, -1]
        if k == 1 and hasattr(model, "pair_repulsion"):
            energy = (
                energy
                + model.pair_repulsion_fn(lengths, species, edges, model.atomic_numbers)[:count]
            )
        if len(model.readouts) == self.depth or k == self.depth:
            readout = model.readouts[k - 1 if len(model.readouts) > 1 else 0]
            energy = energy + readout(h, heads)[:, self.head_index]
        if k < self.depth:
            return torch.cat((h, energy[:, None]), dim=1)
        if hasattr(model, "scale_shift"):
            energy = model.scale_shift(energy, heads)
        return energy + model.atomic_energies_fn(species[:count])[:, self.head_index]

    def _inputs(self, types):
        attrs = torch.nn.functional.one_hot(types, len(self.species)).double()
        h = self.model.node_embedding(attrs)
        embedding = torch.cat((h, h.new_zeros(len(h), 1)), dim=1)
        heads = torch.full_like(types, self.head_index)

        def step(k, sites, state, vectors, edges, count):
            return self._step(attrs, heads, k, sites, state, vectors, edges, count)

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
