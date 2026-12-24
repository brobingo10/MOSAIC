"""Lazy construction and planning for trained models. The solver needs only NumPy."""

import os
from importlib import import_module

from .ifc import Backend, Crystal

_CLASSES = {"tace": "TACE", "mace": "MACE", "nequip": "NequIP", "sevennet": "SevenNet"}
BACKENDS = tuple(_CLASSES)


def load_backend(
    name: str, checkpoint=None, *, model=None, device="cpu", tile=256, **options
) -> Backend:
    """Load a file or snapshot a native model for repeated calculations.

    For MACE, NequIP and SevenNet, model= accepts the upstream PyTorch energy
    module. A file path or module takes precedence over NAME_CHECKPOINT.
    On CPU, row_batch is a positive number of images for batched
    Cartesian derivatives in those three backends. It never exceeds tile in
    use. The default None keeps scalar differentiation. Larger batches can
    use more memory. Set only on a model and device supporting torch.vmap
    through the second backward, as some scripted kernels do not support it.
    For MACE, mace_fast=True requests the OMAT-0-medium bond response.
    Ineligible inputs use the ordinary builder with the requested settings.
    """
    if name != "mace" and "mace_fast" in options:
        raise ValueError("mace_fast requires the mace backend")
    if name == "tace" and "row_batch" in options:
        raise ValueError("row_batch is unavailable for TACE")
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}, choose from {BACKENDS}")
    if model is not None:
        if name == "tace":
            raise ValueError("TACE requires the pinned checkpoint")
        if checkpoint is not None:
            raise ValueError("supply either model or checkpoint")
        from torch.nn import Module

        if not isinstance(model, Module):
            raise TypeError("model must be the native PyTorch module with its trained weights")
        checkpoint = model
    else:
        variable = f"{name.upper()}_CHECKPOINT"
        checkpoint = checkpoint or os.environ.get(variable)
        if not checkpoint:
            raise ValueError(f"provide a checkpoint or set {variable}")
    cls = getattr(import_module(f".{name}", __package__), _CLASSES[name])
    return cls(checkpoint, device=device, tile=tile, **options)


def plan(atoms, backend="tace", **options):
    """Count the image supports before building IFCs. Accept a name or loaded model."""
    crystal = atoms if isinstance(atoms, Crystal) else Crystal.from_ase(atoms)
    if isinstance(backend, str):
        if backend == "tace" and not options:
            # The pinned graph specification is known without importing torch.
            from .tace import plan as tace_plan

            return tace_plan(crystal)
        backend = load_backend(backend, **options)
    elif options:
        raise ValueError("pass model options only with a backend name")
    if not hasattr(backend, "plan"):
        raise ValueError("this backend does not provide a support plan")
    return backend.plan(crystal)
