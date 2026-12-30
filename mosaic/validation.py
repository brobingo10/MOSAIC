"""Image-by-image checks against an independent, complete native energy forward."""

from functools import partial
from itertools import product
from math import isqrt, prod
from os import PathLike
from pathlib import Path

import numpy as np

from ._comparison import TOL, compare, compare_planes, normals, reconstruct
from .backends import _resolve
from .ifc import IFCs, _as_crystal


def _reference(backend, atoms):
    # Use the original model. The reference takes derivatives of the whole
    # upstream energy, without invoking any of the receiver steps.
    from . import _native

    net = backend.model
    limits = None
    if backend.name == "mace":
        energy = partial(_native.mace_energy, net, head=backend.head)
        depth, cutoff = int(net.num_interactions), float(net.r_max)
    elif backend.name == "sevennet":
        energy = partial(_native.sevennet_energy, net, modal=backend.modal)
        depth = sum(name.endswith("_convolution") for name, _ in net.named_children())
        cutoff = float(net.cutoff)
    elif backend.name == "nequip":
        energy = partial(
            _native.nequip_energy, net, species_map=backend.species_map, legacy=backend.legacy
        )
        names = [getattr(m, "original_name", type(m).__name__) for m in net.modules()]
        depth = names.count("ConvNetLayer")
        if "Allegro_Module" in names:
            depth = 1
        cutoff = float(net.metadata["r_max"])
        if backend.type_cutoffs:
            types = [backend.species_map[s] for s in atoms.get_chemical_symbols()]
            limits = np.array([[backend.type_cutoffs[a][b] for b in types] for a in types])
    elif backend.name == "tace":
        if backend.convention != "native":
            raise ValueError("native TACE validation requires convention='native'")
        energy = partial(_native.tace_energy, net)
        depth = len(net.readout_fn.representation.interactions)
        cutoff = float(net.get_cutoff())
    elif callable(getattr(backend, "reference", None)):
        energy = backend.reference
        depth, cutoff = backend.depth, backend.cutoff
        if backend.pair_cutoffs is not None:
            limits = backend.pair_cutoffs[np.ix_(atoms.numbers, atoms.numbers)]
    else:
        raise TypeError("expected a supported local energy backend")
    return energy, _native.candidates(atoms, cutoff, depth, limits)


def _reference_plan(pairs, n, method, repeats):
    from ._native import residue_table

    if method not in ("auto", "direct", "skew"):
        raise ValueError("method must be auto, direct or skew")
    if repeats is not None:
        if method == "skew":
            raise ValueError("explicit repeats require a direct supercell")
        a = np.asarray(repeats)
        if a.dtype.kind not in "iu" or a.shape != (3,) or np.any(a < 1):
            raise ValueError("expected three positive integer repeats")
        dims = tuple(map(int, a))
        return "direct", dims, residue_table(pairs, dims)

    # Ranges are per ordered atom pair, so moving a basis atom to a different
    # cell cannot inflate the reference. Drop redundant axes when possible.
    widths = np.max([np.ptp(images, axis=0) for images in pairs.values()], axis=0) + 1
    choices = product(*[(1, int(w)) for w in widths])
    for dims in sorted(set(choices), key=lambda d: (prod(d), d)):
        if prod(dims) < max(map(len, pairs.values())):
            continue
        try:
            mapping = residue_table(pairs, dims)
        except ValueError:
            continue
        break
    else:
        raise ValueError("could not find an alias-free repeat")
    if method == "skew" or (method == "auto" and n * prod(dims) > 256):
        p = max(2, max(dims))
        while any(p % k == 0 for k in range(2, isqrt(p) + 1)):
            p += 1
        if method == "skew" or p < prod(dims):
            dims = (p, p, p)
            return "skew", dims, residue_table(pairs, dims)
    return "direct", dims, mapping


def validate(
    atoms, backend="auto", *, method="auto", repeats=None, plan_only=False, save=None, **options
):
    """Compare an image IFC build to FP64 derivatives of its native total energy.

    Supply a Crystal, ASE Atoms, structure path, IFCs object or IFC .npz path. Accepts a
    backend name and load options or a loaded backend. The default selects a
    direct repeat for small references and skew cells for larger 3D references.
    Explicit repeats must resolve every candidate translation. With plan_only
    return the reference size before computing any derivatives. A successful
    check can save the IFCs. A disagreement raises ValueError.
    """
    if isinstance(atoms, (str, PathLike)) and Path(atoms).suffix.lower() == ".npz":
        atoms = IFCs.load(Path(atoms).expanduser())
    fc = atoms if isinstance(atoms, IFCs) else None
    crystal = fc.crystal if fc is not None else _as_crystal(atoms)
    backend = _resolve(backend, options)

    from . import _native
    from ._trained import TrainedBackend
    from .tace import TACE

    if not isinstance(backend, (TrainedBackend, TACE)):
        raise TypeError("expected a supported local energy backend")
    if save is not None and plan_only:
        raise ValueError("cannot save IFCs with plan_only")
    if save is not None and Path(save).exists():
        raise FileExistsError(f"refusing to overwrite {save}")

    if fc is not None:
        info = backend.describe()
        if fc.metadata.get("sha256_kind", "file") != info["sha256_kind"]:
            raise ValueError("IFC and reference have different kinds of model digest")
        for key in (
            "backend",
            "sha256",
            "head",
            "modal",
            "model_key",
            "species_map",
            "convention",
            "conversion",
        ):
            if (key in ("backend", "sha256") or key in fc.metadata) and fc.metadata.get(
                key
            ) != info.get(key):
                raise ValueError(f"IFC and reference disagree on {key}")
        if "energy_eV" not in fc.metadata or fc.forces is None:
            raise ValueError("validation requires an archive with energy and forces")

    # Check element coverage and graph differentiability before the ASE walks.
    forecast = backend.plan(crystal)
    atoms = crystal.to_ase()
    energy, pairs = _reference(backend, atoms)
    method, dims, mapping = _reference_plan(pairs, len(atoms), method, repeats)
    p = dims[0]
    if plan_only:
        return dict(
            forecast,
            method=method,
            effective_repeats=dims,
            candidates=len(mapping),
            native_supercells=1 if method == "direct" else p * p + p + 1,
            reference_atoms=len(atoms) * (prod(dims) if method == "direct" else p),
        )
    if fc is None:
        fc = backend.build(crystal)
    # Custom models can have zero or even responses. Negative controls are
    # reported but sensitivity to them is a property of the test geometry.
    # A reference can warm a scripted CUDA graph too. Keep the ordinary
    # executor when the same program will later supply batched derivatives.
    from contextlib import nullcontext

    import torch

    with torch.jit.optimized_execution(False) if backend.device.type == "cuda" else nullcontext():
        if method == "direct":
            ref = _native.direct(energy, atoms, dims)
            result = compare(fc, dims, ref, mapping, controls=False)
            result["native_supercells"] = 1
        else:
            values = [_native.skew_cell(energy, atoms, d, p) for d in normals(p)]
    if method == "skew":
        energies, forces, measured = map(np.stack, zip(*values, strict=True))
        result = compare_planes(
            fc, energies, forces, measured, reconstruct(measured), mapping, controls=False
        )
    errors = result["max_abs"]
    failures = {k: v for k, v in errors.items() if not np.isfinite(v) or v >= TOL}
    if failures:
        raise ValueError(f"native energy validation failed at {TOL} absolute tolerance: {failures}")
    if save is not None:
        fc.save(save)
    return dict(result, method=method, tolerance=TOL, passed=True, metadata=fc.metadata)
