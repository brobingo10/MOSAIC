"""Export selected native networks for use with the torch-only graph adapter."""

from pathlib import Path


def _probes(backend, compiled):
    """Check a saved graph at two sizes including a nonuniform receiver degree.

    Use independently varied vectors, node weights and mixed directions. A
    probe is a conversion check, not an independent crystal IFC validation.
    """
    import torch

    from .graph import _energy

    def evaluate(fn, r, weights, direction):
        x = r.detach().requires_grad_()
        y = _energy(fn(x), len(weights), getattr(backend, "spec", {}))
        if y.ndim == 0:
            weights, y = weights[:1], y.view(1)
        if (
            not isinstance(y, torch.Tensor)
            or y.shape not in (weights.shape, (len(weights), 1))
            or y.dtype != torch.float64
        ):
            raise ValueError("conversion changed the site output shape or precision")
        if not y.requires_grad:
            raise ValueError("conversion requires differentiable site energies")
        y = y.flatten()
        (dy,) = torch.autograd.grad(y @ weights, x, create_graph=True)
        (d2y,) = torch.autograd.grad(dy + x * 0, x, grad_outputs=direction)
        return y.detach(), dy.detach(), d2y

    maximum = [0.0, 0.0, 0.0]
    angular = getattr(backend, "angle_cutoff", None)

    def compare_probe(n):
        atoms = (sorted(backend.species) * n)[:n]
        numbers = torch.tensor(atoms)
        types = torch.tensor([backend.species[z] for z in atoms])
        pairs = [(i, (i + 1) % n) for i in range(n)]
        if n > 2:
            pairs.extend([(1, 4), (2, 0), (2, 1)])
        if angular is not None:
            pairs = list(dict.fromkeys(pairs + [(j, i) for i, j in pairs]))
        edge = torch.tensor(pairs).T.contiguous()
        phase = torch.arange(1, 3 * len(pairs) + 1, dtype=torch.float64).reshape(-1, 3)
        unit = torch.nn.functional.normalize(torch.sin(phase * 1.311), dim=1)
        limits = [
            backend.cutoff
            if backend.pair_cutoffs is None
            else float(backend.pair_cutoffs[atoms[i], atoms[j]])
            for i, j in pairs
        ]
        radii = torch.tensor([min(2.45, min(limit, angular or limit) * 0.71) for limit in limits])
        if backend.radial_cutoffs:
            # Exercise a change of active mask, including an empty inner
            # shell on the two-site graph.
            outer = max(backend.radial_cutoffs)
            radii[:: 1 if n == 2 else 2] = 0.5 * (outer + backend.cutoff)
        r = unit * radii[:, None]
        extra = ()
        if angular is not None:
            from ._bonds import bond_inputs

            for k, (i, j) in enumerate(pairs):
                if i < j:
                    r[pairs.index((j, i))] = -r[k]
            extra = bond_inputs(edge.numpy(), r, angular)
        direction = (phase * 0.491).cos()
        weights = torch.arange(1, n + 1).double().cos()
        if not backend.graph_only:
            embedding, step = backend._inputs(types)

        def original(vectors):
            if backend.name in ("chgnet", "mattersim"):
                return backend._evaluate(types, edge, vectors, *extra)
            if backend.graph_only:
                return backend.model(numbers, edge, vectors, *extra)
            state = embedding
            for k in range(1, backend.depth + 1):
                state = step(k, slice(None), state, vectors, edge, n)
            return state

        first = evaluate(original, r, weights, direction)
        second = evaluate(lambda v: compiled(numbers, edge, v, *extra), r, weights, direction)
        for j, (a, b) in enumerate(zip(first, second, strict=True)):
            delta = (a - b).abs().max().item()
            if not delta < 1e-8:
                raise ValueError(f"portable derivative order {j} failed conversion check ({delta})")
            maximum[j] = max(maximum[j], delta)

    for n in (2, 5):
        compare_probe(n)
    return dict(
        zip(("site_energy_eV", "bond_gradient_eV_A", "bond_hvp_eV_A2"), maximum, strict=True)
    )


def convert_model(backend, output, *, check=None):
    """Write a portable FP64 receiver program from a loaded native CPU backend.

    With check= an ASE structure or Crystal, also compare all image blocks
    to the native energy before writing the artifact. Returns its digest and
    the measured conversion errors. Existing outputs are never overwritten.
    """
    import hashlib
    import json
    import os
    import shutil
    from importlib.metadata import version
    from tempfile import TemporaryDirectory

    import torch

    from ._portable import program
    from ._trained import default_dtype
    from .graph import FORMAT

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if getattr(backend, "name", None) not in (
        "mace",
        "nequip",
        "sevennet",
        "schnet",
        "chgnet",
        "mattersim",
        "tace",
        "tece",
        "prophet",
    ):
        raise ValueError(
            "portable export requires a supported native backend. Use save_graph for local programs"
        )
    if backend.device.type != "cpu":
        raise ValueError("convert the model on CPU, then select a device when loading the result")
    original = backend
    if backend.name == "tace":
        from .tece import TaceExport

        backend = TaceExport(backend)
    info = backend.describe()
    origin = {
        k: info[k]
        for k in (
            "backend",
            "sha256",
            "sha256_kind",
            "head",
            "modal",
            "model_key",
            "species_map",
            "conversion",
            "convention",
        )
        if k in info
    }
    spec = {
        "format": FORMAT,
        "layers": backend.depth,
        "cutoff_A": backend.cutoff,
        "atomic_numbers": sorted(backend.species),
        "name": info["model"],
        "origin": origin,
        "energy_unit": "eV",
        "length_unit": "angstrom",
        "receiver_steps": not backend.graph_only,
        "affine_messages": backend.affine,
    }
    if backend.name in ("chgnet", "mattersim"):
        spec["bond_cutoff_A"] = backend.angle_cutoff
    if backend.requires_neighbors:
        spec["requires_neighbors"] = True
    if backend.radial_cutoffs:
        spec["radial_cutoffs_A"] = list(backend.radial_cutoffs)
    if backend.field_program:
        spec["field_program"] = backend.field_program
    if backend.name == "mace":
        from ._omat import polynomial_limit

        if polynomial_limit(backend) is None:
            spec["polynomial_products"] = True
    if getattr(backend, "max_neighbors", None) is not None:
        spec["max_neighbors"] = backend.max_neighbors
    if backend.pair_cutoffs is not None:
        spec["pair_cutoffs"] = [
            [a, b, float(backend.pair_cutoffs[a, b])]
            for a in backend.species
            for b in backend.species
            if backend.pair_cutoffs[a, b] != backend.cutoff
        ]
    origin["versions"] = {
        k: version(k) for k in (*backend.packages, *backend.dependencies, "torch")
    }
    # Large FP64 programs can exceed a gigabyte. Stream the real archive
    # to a private directory and only publish the bytes we reloaded.
    with TemporaryDirectory(dir=output.parent) as tmp:
        saved = Path(tmp) / "converted.pt"
        with torch.random.fork_rng(devices=[]), default_dtype(torch.float64), torch.enable_grad():
            try:
                compiled = program(backend)
            except (RuntimeError, TypeError, ValueError, torch.jit.Error) as exc:
                raise ValueError(
                    f"the selected {backend.name} network could not be scripted. "
                    f"Use its native environment. {exc}"
                ) from exc
            extra = {"mosaic.json": json.dumps(spec, allow_nan=False)}
            torch.jit.save(compiled, str(saved), _extra_files=extra)
            del compiled
            ready = torch.jit.load(str(saved), map_location="cpu").eval()
            errors = _probes(backend, ready)
            del ready
        with saved.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        report = {"sha256": digest, "spec": spec, "max_abs": errors}
        if check is not None:
            from . import calculate, load_backend, validate
            from ._comparison import block_error, blocks, maximum

            target = load_backend(checkpoint=saved, sha256=digest)
            fc = calculate(check, target)
            del target
            native = calculate(check, original)
            ref = validate(native, original)
            delta = {
                "image_blocks_eV_A2": block_error(blocks(fc), blocks(native)),
                "forces_eV_A": maximum(fc.forces - native.forces),
                "energy_eV": abs(fc.metadata["energy_eV"] - native.metadata["energy_eV"]),
            }
            if (
                not all(v < 1e-8 for v in delta.values())
                or blocks(fc).keys() != blocks(native).keys()
            ):
                raise ValueError(f"portable IFCs failed comparison to native model {delta}")
            report.update(ifc_max_abs=delta, native_max_abs=ref["max_abs"])
        try:
            os.link(saved, output)
        except FileExistsError:
            raise
        except OSError:
            # Filesystems without hard links still get exclusive creation.
            with saved.open("rb") as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return report
