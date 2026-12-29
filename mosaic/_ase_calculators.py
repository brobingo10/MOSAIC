"""Read only the energy-relevant settings of supported ASE calculators."""

from itertools import chain

import torch

from ._accelerate.operators import _local
from .checkpoints import _unwrap, identify

_PACKAGES = {
    "mace": ("mace.modules.", "e3nn."),
    "nequip": ("nequip.nn.", "e3nn."),
    "sevennet": ("sevenn.nn.", "e3nn."),
    "chgnet": ("chgnet.model.", "chgnet.graph."),
}


def _unmodified(model):
    for layer in model.modules():
        if (
            layer._forward_hooks
            or layer._forward_pre_hooks
            or layer._backward_hooks
            or layer._backward_pre_hooks
            or getattr(layer, "_compiled_call_impl", None) is not None
            or (
                "forward" in vars(layer)
                and not isinstance(vars(layer)["forward"], torch.ScriptMethod)
            )
        ):
            raise ValueError("cannot reproduce hooks or customized or compiled forward methods")


def _mace(calc, model):
    from mace.tools import AtomicNumberTable

    if calc.model_type != "MACE" or calc.compute_bec or calc.external_field is not None:
        raise ValueError("requires local MACE without polar, electric field or BEC corrections")
    if calc.use_compile or calc._uses_accelerated_backend:
        raise ValueError("use the original eager, unfused MACE energy model")
    if calc.default_dtype != str(next(model.parameters()).dtype).removeprefix("torch."):
        raise ValueError("inconsistent MACE calculator and model precision")
    if (
        calc.r_max != float(model.r_max)
        or type(calc.z_table) is not AtomicNumberTable
        or "z_to_index" in vars(calc.z_table)
        or list(calc.z_table.zs) != model.atomic_numbers.tolist()
    ):
        raise ValueError("MACE calculator cutoff or species table differs from the model")
    heads = list(getattr(model, "heads", ["Default"]))
    if (
        list(calc.available_heads) != heads
        or not isinstance(calc.head, str)
        or heads.count(calc.head) != 1
    ):
        raise ValueError(f"ambiguous MACE head, select exactly one of {heads}")
    return {"head": calc.head}, {}


def _nequip(calc, model):
    from ase.data import chemical_symbols
    from nequip.data import _nl
    from nequip.data.transforms import (
        ChemicalSpeciesToAtomTypeMapper,
        NeighborListPruneTransform,
        NeighborListTransform,
    )
    from nequip.nn.embedding import EdgeLengthNormalizer
    from nequip.nn.embedding.utils import cutoff_fulldict_to_tensor, cutoff_str_to_fulldict

    if [type(t) for t in calc.transforms] != [
        ChemicalSpeciesToAtomTypeMapper,
        NeighborListTransform,
    ]:
        raise ValueError(
            "require exactly one NequIP chemical species mapper followed by a neighbor list "
            "without extra transforms"
        )
    mapper, neighbors = calc.transforms
    _unmodified(mapper)
    _unmodified(neighbors)
    names = list(model.type_names)
    table = mapper.lookup_table
    if (
        list(mapper.model_type_names) != names
        or len(set(names)) != len(names)
        or table.dtype != torch.long
        or table.ndim != 1
    ):
        raise ValueError("inconsistent NequIP species mapper and model types")
    # The constructor's dict is not retained. The actual lookup buffer can
    # represent custom names, subsets and several symbols sharing a type.
    mapping = {}
    for z, index in enumerate(table.tolist()):
        if index == -1:
            continue
        if not (0 < z < len(chemical_symbols) and 0 <= index < len(names)):
            raise ValueError("invalid NequIP species lookup")
        mapping[chemical_symbols[z]] = names[index]
    if not mapping:
        raise ValueError("empty NequIP species mapping")

    metadata = model.metadata
    if (
        neighbors.backend not in ("ase", "matscipy")
        or neighbors.backend_kwargs
        or _nl.NEIGHBORLIST_BACKEND_OPTIONS[neighbors.backend]
        is not _nl._DEFAULT_NEIGHBORLIST_BACKEND_OPTIONS[neighbors.backend]
        or neighbors.r_max != float(metadata["r_max"])
    ):
        raise ValueError(
            "require the original NequIP cutoff and an unmodified ASE or matscipy list"
        )
    limits = cutoff_str_to_fulldict(metadata.get("per_edge_type_cutoff"), names)
    pruner = neighbors._pruner
    if limits is None:
        if pruner is not None or neighbors.per_edge_type_cutoff is not None:
            raise ValueError("unexpected NequIP cutoff pruning")
    else:
        expected = cutoff_fulldict_to_tensor(limits, names).reciprocal().flatten()
        if (
            type(pruner) is not NeighborListPruneTransform
            or list(neighbors.type_names) != names
            or type(pruner._normalizer) is not EdgeLengthNormalizer
            or not pruner._normalizer._per_edge_type
            or pruner._normalizer.num_types != len(names)
            or not torch.equal(pruner._normalizer._rmax_recip.cpu(), expected)
        ):
            raise ValueError("NequIP neighbor pruning differs from the model's directed cutoffs")
    return {"species_map": mapping}, {"neighbor_list": neighbors.backend}


def _sevennet(calc, model):
    from sevenn import _keys as keys
    from sevenn.nn.force_output import ForceStressOutputFromEdge
    from sevenn.nn.linear import AtomReduce
    from sevenn.nn.node_embedding import OnehotEmbedding

    # SevenNet uses a separate lookup tensor at evaluation time. The
    # configuration and the calculator's admission check alone can be stale.
    embedding = model.onehot_idx_to_onehot
    if (
        not model.eval_type_map
        or model.is_batch_data
        or model.key_atomic_numbers != keys.ATOMIC_NUMBERS
        or model.key_node_feature != keys.NODE_FEATURE
        or calc.cutoff != model.cutoff
        or calc.type_map != model.type_map
        or type(embedding) is not OnehotEmbedding
        or embedding.key_x != keys.NODE_FEATURE
        or embedding.key_output != keys.NODE_FEATURE
        or embedding.key_save != keys.ATOM_TYPE
        or embedding.key_additional_output != keys.NODE_ATTR
    ):
        raise ValueError("inconsistent SevenNet cutoff or species mapping")
    lookup = model.z_to_onehot_tensor
    if (
        lookup.dtype != torch.long
        or lookup.ndim != 1
        or {z: t for z, t in enumerate(lookup.tolist()) if t != -1} != model.type_map
    ):
        raise ValueError("SevenNet species lookup differs from the model type map")
    choices = model.modal_map or {}
    if bool(choices) != bool(model.eval_modal_map) or bool(choices) != (calc.modal is not None):
        raise ValueError(f"ambiguous SevenNet modal, choose from {list(choices)}")
    if choices:
        modal = model.one_hot_modality
        if (
            calc.modal not in choices
            or type(modal) is not OnehotEmbedding
            or modal.key_x != keys.MODAL_TYPE
            or modal.key_output != keys.MODAL_ATTR
            or sorted(choices.values()) != list(range(modal.num_classes))
        ):
            raise ValueError(f"invalid SevenNet modality mapping, available {list(choices)}")
    reduction, output = model.reduce_total_enegy, model.force_output
    if (
        type(reduction) is not AtomReduce
        or reduction.key_input != keys.ATOMIC_ENERGY
        or reduction.key_output != keys.PRED_TOTAL_ENERGY
        or type(output) is not ForceStressOutputFromEdge
        or output.key_energy != keys.PRED_TOTAL_ENERGY
        or output.key_force != keys.PRED_FORCE
        or output.key_edge != keys.EDGE_VEC
        or output.key_edge_idx != keys.EDGE_IDX
        or model.key_grad != keys.EDGE_VEC
    ):
        raise ValueError("requires SevenNet total energy with its native force output")
    return {"modal": calc.modal}, {}


def _chgnet(calc, model):
    from chgnet.graph.converter import CrystalGraphConverter

    if (
        type(model.graph_converter) is not CrystalGraphConverter
        or "predict_graph" in vars(model)
        or "_compute" in vars(model)
    ):
        raise ValueError("requires native CHGNet graph construction and energy prediction")
    return {}, {
        "native_intensive": model.is_intensive,
        "on_isolated_atoms": model.graph_converter.on_isolated_atoms,
    }


def extract(family, calc):
    """Return the single eager model, loader selections and source precision."""
    if any(
        key in vars(calc)
        for key in (
            "calculate",
            "get_property",
            "get_potential_energy",
            "get_forces",
            "_atoms_to_batch",
            "atoms_to_data",
            "call_model",
            "save_extra_outputs",
            "output_to_results",
        )
    ):
        raise ValueError("cannot verify overridden ASE calculator methods")
    if family in ("mace", "nequip") and (
        calc.energy_units_to_eV != 1 or calc.length_units_to_A != 1
    ):
        raise ValueError("unsupported unit conversion, require native eV and Angstrom units")
    if family == "mace":
        if calc.num_models != 1 or len(calc.models) != 1:
            raise ValueError("MACE committee energies require aggregation, supply a single model")
        (model,) = calc.models
    else:
        model = calc.model
    if (
        not isinstance(model, torch.nn.Module)
        or isinstance(model, (torch.jit.ScriptModule, torch.nn.ModuleDict))
        or _unwrap(model) is not model
        or getattr(model, "is_compile_graph_model", False)
        or identify(model=model)["backend"] != family
    ):
        raise ValueError(
            f"expected one eager {family} energy module. For compiled calculators "
            "load the original trained model with mosaic.load_backend."
        )
    _unmodified(model)
    _local(model, *_PACKAGES[family])
    device = torch.device(calc.device)
    source = next(model.parameters()).device
    if device.type != source.type or (
        device.type == "cuda" and device.index is not None and device != source
    ):
        raise ValueError("calculator device differs from the live model")
    dtypes = {t.dtype for t in chain(model.parameters(), model.buffers()) if t.is_floating_point()}
    if not dtypes or not dtypes <= {torch.float32, torch.float64}:
        raise ValueError("requires FP32 or FP64 model tensors")
    adapter = {"mace": _mace, "nequip": _nequip, "sevennet": _sevennet, "chgnet": _chgnet}
    selection, details = adapter[family](calc, model)
    details.update(
        device=str(source),
        floating_dtypes=sorted(str(dtype).removeprefix("torch.") for dtype in dtypes),
        promoted_to_float64=torch.float32 in dtypes,
    )
    return model, selection, details
