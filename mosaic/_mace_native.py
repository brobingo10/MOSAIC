"""Restore authorized native MACE modules on the CPU before device placement."""

import io
import math
import pickle
from numbers import Real
from types import SimpleNamespace

import torch


def _codegen(state):
    """Restore e3nn 0.4.4's nested archives with the outer storage mapping."""
    # The mixin otherwise uses jit.load(BytesIO(...)) with no map_location.
    # Supply the children directly, preserving the list used by later copies.
    programs = state.pop("__codegen__")
    children = state["_modules"].copy()
    for name, program in programs.items():
        if not isinstance(name, str) or name in children or not isinstance(program, bytes):
            raise ValueError("invalid e3nn code generation state")
        children[name] = torch.jit.load(io.BytesIO(program), map_location="cpu")
    state["_modules"] = children
    return list(programs)


def _normalization(state):
    # MACE 0.3.17 promotes a legacy scalar to the dtype of the first weight
    # during __setstate__. A later .double() cannot undo that rounding.
    key = "avg_num_neighbors"
    value = state.pop(key)
    if key in state["_buffers"]:
        raise ValueError("conflicting or invalid legacy MACE normalization")
    state["_buffers"] = state["_buffers"].copy()
    state["_buffers"][key] = _neighbor_tensor(value)


def _neighbor_tensor(value):
    if type(value) is torch.Tensor and value.numel() == 1:
        value = value.item()
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("invalid legacy MACE normalization")
    return torch.tensor(float(value), dtype=torch.float64, device="cpu")


def preserve_scalars(original, private):
    """Deepcopy of a live legacy module can trigger the same lossy migration."""
    from mace.modules.blocks import InteractionBlock

    for path, layer in original.named_modules():
        if isinstance(layer, InteractionBlock) and "avg_num_neighbors" in vars(layer):
            value = _neighbor_tensor(vars(layer)["avg_num_neighbors"])
            copied = private.get_submodule(path)
            copied.avg_num_neighbors = value.to(copied.avg_num_neighbors.device)


def read_native(source):
    """Specialize only this trusted torch.load, never process-wide PyTorch hooks.

    This is the executable full-module path. It must only run on a private
    snapshot after authorization. Tensor checkpoints use weights_only=True.
    """
    from e3nn.util.codegen import CodeGenMixin
    from mace.modules.blocks import InteractionBlock

    normalized = mapped = 0

    class Unpickler(pickle._Unpickler):
        # Python's BUILD dispatch is the point just before __setstate__, with
        # memo references resolved and tensors already mapped by torch.load.
        dispatch = pickle._Unpickler.dispatch.copy()

        def load_build(self):
            nonlocal mapped, normalized
            module, state = self.stack[-2:]
            programs = None
            if isinstance(state, dict):
                if isinstance(module, CodeGenMixin) and isinstance(state.get("__codegen__"), dict):
                    self.stack[-1] = state = state.copy()
                    programs = _codegen(state)
                    mapped += len(programs)
                if isinstance(module, InteractionBlock) and "avg_num_neighbors" in state:
                    self.stack[-1] = state = state.copy()
                    _normalization(state)
                    normalized += 1
            super().load_build()
            if programs is not None:
                module.__codegen__ = programs

        dispatch[pickle.BUILD[0]] = load_build

    def load(stream, **kwargs):
        # Non-ZIP torch.save streams also contain standalone header records.
        return Unpickler(stream, **kwargs).load()

    reader = SimpleNamespace(__name__=__name__, Unpickler=Unpickler, load=load)
    payload = torch.load(source.path, pickle_module=reader, map_location="cpu", weights_only=False)
    if mapped:
        source.restoration["nested_scripts_cpu"] = mapped
    if normalized:
        source.restoration["legacy_neighbor_scalars"] = normalized
    return payload
