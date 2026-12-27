"""SevenNet E(3) checkpoints, including species and modality-dependent readouts."""

from importlib.metadata import version

import torch
from torch.nn.functional import one_hot

from ._trained import TrainedBackend, default_dtype
from ._weights import model_source, strict_load, unpack
from .checkpoints import SEVENNET as _PUBLISHED


def _load(checkpoint, sha256, trust_checkpoint):
    with model_source(checkpoint, "sevennet", sha256=sha256, trust_checkpoint=trust_checkpoint) as (
        source,
        digest,
    ):
        if version("sevenn") != "0.13.0":
            raise ValueError("requires sevenn 0.13.0")
        payload = unpack(source)
        if isinstance(payload, torch.nn.Module):
            source = payload
            from sevenn.nn.sequential import AtomGraphSequential

            if type(source) is not AtomGraphSequential or not source.type_map:
                raise ValueError("expected a native SevenNet AtomGraphSequential with a type map")
            depth = sum(k.endswith("_convolution") for k, _ in source.named_children())
            return source, depth, digest, []

        from copy import deepcopy

        from sevenn import _keys as keys
        from sevenn.checkpoint import _config_cp_routine
        from sevenn.model_build import build_E3_equivariant_model
        from sevenn.scripts.backward_compatibility import patch_state_dict_if_old

        # Use the native checkpoint builder's steps separately. Legacy
        # conversion mutates the instruction order and must run exactly once.
        # Promote the module *before* loading to preserve FP64 training weights.
        with default_dtype(torch.float32):
            original, raw = payload
            if keys.TYPE_MAP in original:
                # JSON object keys are strings, including atomic numbers.
                table = original[keys.TYPE_MAP]
                numbers = {int(z): i for z, i in table.items()}
                if len(numbers) != len(table):
                    raise ValueError("duplicate SevenNet atomic number")
                original[keys.TYPE_MAP] = numbers
            original = _config_cp_routine(original)
            config = deepcopy(original)
            if config.get(keys.INTERACTION_TYPE) != "nequip":
                raise ValueError("expected a SevenNet E(3) training checkpoint")
        # Training may have used an accelerated tensor product. Only run
        # native e3nn operations in the derivative path, even on CUDA.
        cueq = config.get(keys.CUEQUIVARIANCE_CONFIG, {}).get("use", False)
        flags = {
            "cueq": cueq,
            "flash_tp": config.get(keys.USE_FLASH_TP),
            "oeq": config.get(keys.USE_OEQ),
        }
        converted = [name for name, value in flags.items() if value]
        config[keys.CUEQUIVARIANCE_CONFIG] = {"use": False}
        config[keys.USE_FLASH_TP] = config[keys.USE_OEQ] = False
        dtype = next((v.dtype for k, v in raw.items() if "_w3j_" in k), torch.float32)
        with default_dtype(dtype):
            model = build_E3_equivariant_model(config)
            state = patch_state_dict_if_old(raw, original, model)
            if converted:
                state = _native_state(model, state, original, cueq)
        strict_load(model, state, source)
        return model, int(config[keys.NUM_CONVOLUTION]), digest, converted


def _native_state(model, source, config, cueq):
    """Convert the stored tensor-product layout with SevenNet's own routine.

    The upstream converter starts with a fully initialized model. Never
    silently accept a fresh parameter where fitted data were expected.
    """
    from sevenn.checkpoint import _convert_e3nn_and_cueq

    state = _convert_e3nn_and_cueq(source, model.state_dict(), config, from_cueq=cueq)
    for name, param in model.named_parameters():
        if param.numel() and (
            name not in source or not torch.equal(state[name].reshape(-1), source[name].reshape(-1))
        ):
            raise ValueError(f"SevenNet conversion did not preserve parameter {name}")
    return state


def _split(model, depth):
    """Each gated interaction is one hop. Reject unaccounted energy terms."""
    from e3nn.o3 import TensorProduct
    from sevenn.nn.convolution import IrrepsConvolution

    blocks = [
        [
            f"{k}_{part}"
            for part in (
                "self_connection_intro",
                "self_interaction_1",
                "convolution",
                "self_interaction_2",
                "self_connection_outro",
                "equivariant_gate",
            )
        ]
        for k in range(depth)
    ]
    readout = (
        ["readout_FCN"]
        if hasattr(model, "readout_FCN")
        else ["reduce_input_to_hidden", "reduce_hidden_to_energy"]
    )
    expected = ["edge_embedding", "onehot_idx_to_onehot"]
    if model.modal_map:
        expected.append("one_hot_modality")
    expected.append("onehot_to_feature_x")
    for group in blocks:
        expected.extend(group)
    expected.extend(readout)
    # SevenNet spells its sum module "reduce_total_enegy".
    expected.extend(["rescale_atomic_energy", "reduce_total_enegy", "force_output"])
    if (
        [key for key, _ in model.named_children()] != expected
        or model.reduce_total_enegy.reduce != "sum"
        or model.reduce_total_enegy.constant != 1
    ):
        raise ValueError("unsupported SevenNet layer sequence or energy reduction")
    for k in range(depth):
        conv = getattr(model, f"{k}_convolution")
        if type(conv) is not IrrepsConvolution or type(conv.convolution) is not TensorProduct:
            raise ValueError("expected native e3nn SevenNet convolutions")
    return [[getattr(model, name) for name in group] for group in blocks], [
        getattr(model, name) for name in readout
    ]


class SevenNet(TrainedBackend):
    """Native SevenNet checkpoint. Specify modal for multi-fidelity weights."""

    name = "sevennet"
    packages = ("sevenn", "torch-geometric")

    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        tile=256,
        modal=None,
        sha256=None,
        trust_checkpoint=False,
        row_batch=None,
        engine=None,
    ):
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
        model, self.depth, self.sha256, self.converted = _load(checkpoint, sha256, trust_checkpoint)
        model.set_is_batch_data(False)
        model.eval_type_map = True
        model.eval_modal_map = bool(model.modal_map)
        self.cutoff = float(model.cutoff)
        # Some universal checkpoints reserve type zero for a dummy species.
        self.species = {int(z): int(i) for z, i in model.type_map.items() if z != 0}
        count = model.onehot_idx_to_onehot.num_classes
        if any(i >= count for i in self.species.values()):
            raise ValueError("invalid SevenNet type map")
        choices = model.modal_map or {}
        if choices and modal is None and len(choices) == 1:
            modal = next(iter(choices))
        if (choices or modal is not None) and modal not in choices:
            raise ValueError(f"choose a SevenNet modal from {list(choices)}")
        self.modal = modal
        self.blocks, self.readout = _split(model, self.depth)
        self.affine = all(
            type(group[0]).__name__ in ("SelfConnectionIntro", "SelfConnectionLinearIntro")
            and [type(a).__name__ for a in group[1:]]
            == [
                "IrrepsLinear",
                "IrrepsConvolution",
                "IrrepsLinear",
                "SelfConnectionOutro",
                "EquivariantGate",
            ]
            and not group[2].is_parallel
            for group in self.blocks
        )
        # Some versions keep fixed coefficients outside the tensor ledger.
        # Move and track them with the model without adding a checkpoint key.
        basis = model.edge_embedding.basis_function
        if "coeffs" in vars(basis) and isinstance(basis.coeffs, torch.Tensor):
            coeffs = basis.coeffs
            del basis.coeffs
            basis.register_buffer("coeffs", coeffs, persistent=False)
        self._prepare(model)

    def _message_steps(self):
        from ._portable import _SevenStep

        return [_SevenStep(self, k) for k in range(self.depth)]

    def _inputs(self, types):
        from sevenn import _keys as keys

        m = self.model
        # The upstream one-hot module ends in .float(). Construct the same
        # exact zeros and ones directly at the dtype of the promoted linears.
        attrs = one_hot(types, m.onehot_idx_to_onehot.num_classes).double()
        fixed = {}
        if self.modal is not None:
            idx = torch.tensor(m.modal_map[self.modal], device=types.device)
            fixed[keys.MODAL_TYPE] = idx
            fixed[keys.MODAL_ATTR] = one_hot(idx, m.one_hot_modality.num_classes).double()
        embedding = m.onehot_to_feature_x({keys.NODE_FEATURE: attrs, **fixed})[keys.NODE_FEATURE]

        def step(k, sites, state, vectors, edges, count):
            data = {
                **fixed,
                keys.NODE_FEATURE: state,
                keys.NODE_ATTR: attrs[sites],
                keys.ATOM_TYPE: types[sites],
                keys.EDGE_IDX: edges,
                keys.EDGE_VEC: vectors,
            }
            data = m.edge_embedding(data)
            for module in self.blocks[k - 1]:
                data = module(data)
            if k < self.depth:
                return data[keys.NODE_FEATURE][:count]
            for module in self.readout:
                data = module(data)
            return m.rescale_atomic_energy(data)[keys.ATOMIC_ENERGY][:count]

        return embedding, step

    def _details(self):
        return {
            "model": _PUBLISHED.get(self.sha256, "SevenNet"),
            "modal": self.modal,
            "converted_from": list(self.converted),
            "modalities": list(self.model.modal_map or {}),
            "interactions": [type(group[2]).__name__ for group in self.blocks],
            "self_connections": [type(group[0]).__name__ for group in self.blocks],
            "readouts": [type(module).__name__ for module in self.readout],
            "rescale": type(self.model.rescale_atomic_energy).__name__,
        }
