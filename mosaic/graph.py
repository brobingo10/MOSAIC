"""Site-energy adapter for finite-range PyTorch programs, including TorchScript."""

import json

import numpy as np
import torch

from ._trained import TrainedBackend, default_dtype, model_source
from ._weights import restore

FORMAT = "mosaic.graph/1"


def receiver_model(
    embedding,
    steps,
    *,
    atomic_numbers,
    cutoff_A,
    pair_cutoffs=(),
    name="Receiver model",
    affine_messages=False,
):
    """Create a local model from a type embedding and one-hop PyTorch modules.

    Type indices follow atomic_numbers in the given order. Each step gets
    (type_indices, features, center_first_edges, vectors, receiver_count).
    It returns features for the first receiver_count nodes, shape [count,C].
    A row can depend only on that center and its incoming neighbors. The
    last step returns [count,1] site energies in eV. See COMPATIBILITY.md
    for the additional constraints on the optional affine pre/finish split.
    """
    from ._portable import Program

    steps = list(steps)
    if not isinstance(embedding, torch.nn.Module) or not all(
        isinstance(step, torch.nn.Module) for step in steps
    ):
        raise ValueError("embedding and steps must be PyTorch modules")
    elements = list(atomic_numbers)
    spec = _check_spec(
        {
            "format": FORMAT,
            "name": name,
            "energy_unit": "eV",
            "length_unit": "angstrom",
            "layers": len(steps),
            "atomic_numbers": elements,
            "cutoff_A": cutoff_A,
            "pair_cutoffs": list(pair_cutoffs),
            "receiver_steps": True,
            "affine_messages": affine_messages,
        }
    )
    model = Program({z: i for i, z in enumerate(elements)}, embedding, steps)
    model.mosaic_spec = spec
    return model


def _steps(model):
    # Module.children() deduplicates a recurrent layer with shared weights.
    return list(model.steps._modules.values())


def _check_spec(spec):
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise ValueError(f"expected a {FORMAT} site energy specification")
    if spec.get("energy_unit") != "eV" or spec.get("length_unit") != "angstrom":
        raise ValueError("site energies must be in eV and lengths in angstrom")
    elements = spec.get("atomic_numbers")
    if (
        not isinstance(elements, list)
        or not elements
        or any(type(z) is not int or not 1 <= z <= 118 for z in elements)
        or len(set(elements)) != len(elements)
    ):
        raise ValueError("expected distinct supported atomic numbers")
    if type(spec.get("layers")) is not int or spec["layers"] < 1:
        raise ValueError("layers must bound the number of neighborhood hops")
    if type(spec.get("cutoff_A")) not in (int, float) or not 0 < spec["cutoff_A"] < float("inf"):
        raise ValueError("expected a positive finite cutoff_A")
    radii = spec.get("radial_cutoffs_A", [])
    if not isinstance(radii, list) or any(
        type(r) not in (int, float) or not 0 < r < spec["cutoff_A"] for r in radii
    ):
        raise ValueError("radial_cutoffs_A must list positive internal radii below cutoff_A")
    if type(spec.get("requires_neighbors", False)) is not bool:
        raise ValueError("requires_neighbors must be a boolean")
    if type(spec.get("receiver_steps", False)) is not bool:
        raise ValueError("receiver_steps must be a boolean")
    if spec.get("energy_output", "site") not in ("site", "total", "mean"):
        raise ValueError("energy_output must be site, total or mean")
    if "energy_key" in spec and (not isinstance(spec["energy_key"], str) or not spec["energy_key"]):
        raise ValueError("energy_key must name a tensor in the output dictionary")
    if spec.get("receiver_steps") and (
        "energy_key" in spec or spec.get("energy_output", "site") != "site"
    ):
        raise ValueError("receiver programs return a site energy tensor")
    if type(spec.get("affine_messages", False)) is not bool:
        raise ValueError("affine_messages must be a boolean")
    angle_limit = spec.get("bond_cutoff_A")
    if angle_limit is not None and (
        spec.get("receiver_steps")
        or type(angle_limit) not in (float, int)
        or not 0 < angle_limit <= spec["cutoff_A"]
    ):
        raise ValueError("bond_cutoff_A requires a whole graph and a radius within cutoff_A")
    maximum = spec.get("max_neighbors")
    if maximum is not None and (type(maximum) is not int or maximum < 1):
        raise ValueError("max_neighbors must be a positive integer")
    limits = spec.get("pair_cutoffs", [])
    if not isinstance(limits, list):
        raise TypeError("expected a list of directed pair cutoffs")
    seen = set()
    for entry in limits:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            raise ValueError("expected [center, neighbor, cutoff] for each directed pair")
        i, j, limit = entry
        if (
            type(i) is not int
            or type(j) is not int
            or i not in elements
            or j not in elements
            or type(limit) not in (float, int)
            or not 0 < limit <= spec["cutoff_A"]
            or (i, j) in seen
        ):
            raise ValueError("invalid or duplicate directed pair cutoff")
        seen.add((i, j))
    return json.loads(json.dumps(spec, allow_nan=False))


def _energy(output, n, spec):
    """Normalize an explicit graph contract to a vector of sites or one total."""
    if "energy_key" in spec:
        key = spec["energy_key"]
        if not isinstance(output, dict) or key not in output:
            raise ValueError(f"missing graph energy tensor {key!r}")
        output = output[key]
    if not isinstance(output, torch.Tensor):
        raise TypeError("expected a graph energy tensor")
    reduction = spec.get("energy_output", "site")
    if reduction == "site":
        if output.shape not in ((n,), (n, 1)):
            raise ValueError("graph model must return one site energy per node")
        return output.flatten()
    if output.numel() != 1:
        raise ValueError("expected a scalar graph energy")
    value = output.reshape(())
    return value * n if reduction == "mean" else value


def save_graph(model, path, *, spec=None, format="torchscript"):
    """Save an FP64 site-energy module with a self-describing graph contract.

    Select format="torch-export" for a torch.export program with dynamic
    site and edge axes. The default TorchScript path supports scriptable
    data-dependent control flow. Both save private copies in evaluation mode.
    """
    import hashlib
    import io
    from copy import deepcopy
    from pathlib import Path

    from ._portable import script_functions
    from .conversion import _probes

    if Path(path).exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    backend = GraphModel(model, spec=spec)
    spec = backend.spec
    net = deepcopy(backend.model)
    extra = {"mosaic.json": json.dumps(spec, allow_nan=False)}
    if format == "torchscript":
        with script_functions():
            data = torch.jit.script(net).save_to_buffer(_extra_files=extra)
        ready = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
    elif format == "torch-export":
        if spec.get("receiver_steps") or spec.get("bond_cutoff_A"):
            raise ValueError("torch.export supports the three-input site-energy interface")
        n = torch.export.Dim("sites", min=1)
        e = torch.export.Dim("bonds", min=0)
        graph = _example(spec, 4)
        with default_dtype(torch.float64):
            ep = torch.export.export(
                net, graph, dynamic_shapes=({0: n}, {1: e}, {0: e}), strict=False
            )
        buffer = io.BytesIO()
        torch.export.save(ep, buffer, extra_files=extra)
        data = buffer.getvalue()
        ready = torch.export.load(io.BytesIO(data)).module()
    else:
        raise ValueError("format must be torchscript or torch-export")
    with default_dtype(torch.float64), torch.enable_grad():
        errors = _probes(backend, ready)
    with Path(path).open("xb") as f:
        f.write(data)
    return {"sha256": hashlib.sha256(data).hexdigest(), "spec": spec, "max_abs": errors}


def _example(spec, n):
    numbers = torch.tensor((spec["atomic_numbers"] * n)[:n], dtype=torch.long)
    i = torch.arange(n)
    edges = torch.stack((torch.cat((i, i)), torch.cat((i.roll(-1), i.roll(1)))))
    phase = torch.arange(1, 6 * n + 1, dtype=torch.float64).reshape(-1, 3)
    vectors = torch.nn.functional.normalize(phase.sin(), dim=1) * (0.5 * spec["cutoff_A"])
    return numbers, edges, vectors


class GraphModel(TrainedBackend):
    """Differentiate a full local energy network without decomposing its layers.

    forward(atomic_numbers, edge_index, vectors) returns [N] or [N,1] site
    energies by default. A declared total or mean must reduce those same
    local terms. Edge row zero is the center, row one is the neighbor. Vectors
    point from center to neighbor. Each site term must be independent of
    data outside the declared number of hops, including at the graph boundary.
    """

    name = "graph"
    graph_only = False
    dependencies = packages = ()

    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        tile=256,
        row_batch=None,
        engine=None,
        spec=None,
        sha256=None,
        trust_checkpoint=False,
    ):
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
        with model_source(
            checkpoint, self.name, sha256=sha256, trust_checkpoint=trust_checkpoint
        ) as (source, self.sha256):
            fmt = None if isinstance(source, torch.nn.Module) else source.info["format"]
            if fmt in ("torchscript", "torch-export"):
                if source.template is not None or source.config is not None:
                    raise ValueError("the program embeds its own architecture")
                extra = {"mosaic.json": ""}
                if fmt == "torch-export":
                    with source.path.open("rb") as f:
                        ep = torch.export.load(f, extra_files=extra)
                    if (
                        ep.graph_signature.buffers_to_mutate
                        or ep.graph_signature.user_inputs_to_mutate
                    ):
                        raise ValueError("site-energy programs may not mutate buffers or inputs")
                    model = ep.module()
                else:
                    model = torch.jit.load(str(source.path), map_location="cpu", _extra_files=extra)
                embedded = json.loads(extra["mosaic.json"]) if extra["mosaic.json"] else None
            else:
                model = restore(source)
                embedded = getattr(model, "mosaic_spec", None)
        if spec is not None and embedded is not None and spec != embedded:
            raise ValueError("conflicting site energy specifications")
        self.spec = _check_spec(embedded if embedded is not None else spec)
        self.cutoff = float(self.spec["cutoff_A"])
        self.radial_cutoffs = tuple(self.spec.get("radial_cutoffs_A", ()))
        self.requires_neighbors = self.spec.get("requires_neighbors", False)
        self.angle_cutoff = self.spec.get("bond_cutoff_A")
        self.depth = self.spec["layers"]
        self.species = {z: z for z in self.spec["atomic_numbers"]}
        self.graph_only = not self.spec.get("receiver_steps", False)
        if self.spec.get("energy_output", "site") != "site":
            self.primitive_energy = self._periodic_value
        if self.graph_only and self.engine not in ("graph", "auto", "fields"):
            raise ValueError("whole graph models require the graph engine")
        if not self.graph_only and (
            not all(hasattr(model, attr) for attr in ("steps", "lookup", "embedding"))
            or len(_steps(model)) != self.depth
            or model.lookup.shape != (119,)
            or model.lookup.dtype != torch.long
            or (model.lookup[list(self.species)] < 0).any()
        ):
            raise ValueError("inconsistent portable receiver steps or type lookup")
        self.affine = self.spec.get("affine_messages", False)
        if type(self.affine) is not bool or (
            self.affine
            and (
                self.graph_only
                or any(
                    not hasattr(step, "pre") or not hasattr(step, "finish")
                    for step in _steps(model)
                )
            )
        ):
            raise ValueError("invalid affine receiver contract")
        if "pair_cutoffs" in self.spec:
            self.pair_cutoffs = np.full((119, 119), self.cutoff)
            for i, j, limit in self.spec["pair_cutoffs"]:
                self.pair_cutoffs[i, j] = limit
        if "field_program" in self.spec:
            self.field_program = self.spec["field_program"]
            if self.field_program == "chgnet":
                if (
                    self.angle_cutoff is None
                    or getattr(model, "original_name", None) != "_BondEnergy"
                    or len(list(model.layers.children())) != self.depth
                ):
                    raise ValueError("invalid joint atom, bond and angle program")
            elif self.field_program == "mattersim":
                if (
                    self.angle_cutoff is None
                    or getattr(model, "original_name", None) != "_MatterEnergy"
                    or len(list(model.graph_conv.children())) != self.depth
                ):
                    raise ValueError("invalid directed bond program")
            elif self.field_program == "schnet":
                if not self.affine or any(
                    getattr(step, "original_name", None) != "_SchNetStep" for step in _steps(model)
                ):
                    raise ValueError("invalid continuous filter program")
            else:
                raise ValueError("unknown field program")
        elif (
            self.graph_only
            and self.primitive_energy is None
            and callable(getattr(model, "mosaic_fields", None))
        ):
            self.field_program = "custom"
        self._prepare(model, exported=fmt == "torch-export")
        self.polynomial = self.spec.get("polynomial_products", False)
        if (
            type(self.polynomial) is not bool
            or self.polynomial
            and (self.graph_only or self.affine or not isinstance(model, torch.jit.ScriptModule))
        ):
            raise ValueError("invalid polynomial receiver contract")
        if self.engine == "product" and not self.polynomial:
            raise ValueError("product requires a polynomial MACE program")
        if self.polynomial:
            from ._trained import state_signature

            self._product_state = state_signature(self.model)

    def _strategy(self, support):
        if self.polynomial and self.engine in ("auto", "product"):
            from ._omat import polynomial_limit, portable_view
            from ._trained import state_signature

            reason = polynomial_limit(portable_view(self))
            if self._product_state is None or self._product_state != state_signature(self.model):
                reason = "modified or instrumented model"
            if any(len(edges) == 0 for edges in support.edges):
                reason = "empty receiver neighborhood"
            if reason is None:
                return None, {
                    "engine": "product",
                    "derivative_batch": None,
                    "engine_reason": "portable MACE products",
                }
            if self.engine == "product":
                raise ValueError(f"unsupported product engine: {reason}")
            graph, info = super()._strategy(support)
            info.update(mace_engine="generic", mace_fallback=reason)
            return graph, info
        return super()._strategy(support)

    def _build_on_support(self, crystal, support, types, meta, graph):
        if meta["engine"] == "product":
            from . import _omat

            return _omat.build(
                _omat.portable_view(self), crystal, support, self.model.lookup[types], meta
            )
        return super()._build_on_support(crystal, support, types, meta, graph)

    def _support(self, crystal):
        support, gap = super()._support(crystal)
        maximum = self.spec.get("max_neighbors")
        if maximum is not None and support.degree > maximum:
            raise ValueError("max_neighbors would truncate the periodic radius graph")
        if self.angle_cutoff is not None:
            from ._bonds import bond_gap

            gap = bond_gap(crystal, support, gap, self.angle_cutoff)
        return support, gap

    def _details(self):
        return {
            "model": self.spec.get("name", type(self.model).__name__),
            "graph_format": FORMAT,
            "energy_output": self.spec.get("energy_output", "site"),
            "energy_key": self.spec.get("energy_key"),
            "receiver_steps": not self.graph_only,
            "affine_messages": self.affine,
            "polynomial_products": self.polynomial,
            "origin": self.spec.get("origin"),
            "radial_cutoffs_A": list(self.radial_cutoffs),
            "requires_neighbors": self.requires_neighbors,
            "pair_cutoffs": self.spec.get("pair_cutoffs"),
            "max_neighbors": self.spec.get("max_neighbors"),
            "bond_cutoff_A": self.angle_cutoff,
        }

    def _affine_steps(self, types):
        return self.model.lookup[types], _steps(self.model)

    def _inputs(self, types):
        indices = self.model.lookup[types]
        steps = _steps(self.model)

        def step(k, sites, state, vectors, edges, count):
            return steps[k - 1](indices[sites], state, edges, vectors, count)

        return self.model.embedding(indices), step

    def _site_energies(self, types, edges, vectors, graph):
        if not self.graph_only:
            return super()._site_energies(types, edges, vectors, graph)
        extra = ()
        if self.angle_cutoff is not None:
            from ._bonds import bond_inputs

            extra = bond_inputs(graph.links, vectors, self.angle_cutoff)
        values = _energy(self.model(types, edges, vectors, *extra), len(types), self.spec)
        return values[: graph.roots] if values.ndim else values

    def _periodic_value(self, types, support, vectors):
        links = np.stack((support.dst, support.src))
        edge = torch.as_tensor(links, dtype=torch.long, device=self.device)
        extra = ()
        if self.angle_cutoff is not None:
            from ._bonds import bond_inputs

            extra = bond_inputs(links, vectors, self.angle_cutoff, -support.S)
        return _energy(self.model(types, edge, vectors, *extra), len(types), self.spec)

    def reference(self, atoms):
        from ._native import periodic_edges

        with default_dtype(torch.float64):
            x, numbers, edge, vectors, shifts = periodic_edges(
                atoms, self.cutoff, self.device, self.pair_cutoffs, shifts=True
            )
            extra = ()
            if self.angle_cutoff is not None:
                from ._bonds import bond_inputs

                extra = bond_inputs(edge.cpu().numpy(), vectors, self.angle_cutoff, shifts)
            values = self.model(numbers, edge, vectors, *extra)
            total = _energy(values, len(numbers), self.spec).sum()
            # A valid isolated-site energy can be a pure lookup.
            return total if len(vectors) else total + x.sum() * 0, x
