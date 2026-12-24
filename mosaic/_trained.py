"""Shared checkpoint handling and image construction for local PyTorch models."""

import hashlib
import json
import math
import pickle
import sys
from contextlib import contextmanager, nullcontext, redirect_stdout
from copy import deepcopy
from importlib.metadata import version
from itertools import chain
from zipfile import BadZipFile

import numpy as np
import torch

from ._graph import GraphLimit, Neighborhood, graph_response
from ._response import image_response
from ._support import Support, periodic_graph
from .backends import ENGINES
from .checkpoints import _File, _snapshot
from .ifc import Crystal, IFCs


@contextmanager
def default_dtype(dtype):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous)


def state_signature(model):
    """Track replacement, hooks and in-place edits of the frozen loaded network.

    The file digest authorizes the initial model. Tensor version counters only
    detect ordinary PyTorch mutations. Callers must keep the backend immutable.
    """
    modules = []
    for module in model.modules():
        if (
            module.training
            or module._forward_hooks
            or module._forward_pre_hooks
            or module._backward_hooks
            or module._backward_pre_hooks
        ):
            return None
        modules.append((type(module), id(module)))
    tensors = []
    for t in chain(model.parameters(), model.buffers()):
        if (
            t.requires_grad
            or t.is_inference()
            or (t.is_floating_point() and t.dtype != torch.float64)
        ):
            return None
        tensors.append((id(t), t.data_ptr(), t._version, t.device, t.dtype, t.size()))
    return modules, tensors


def _state_digest(model):
    """Hash named tensors of a live model, before any dtype promotion."""
    return _tensor_digest(model.state_dict())


def _tensor_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("expected a model state of dense tensors")
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":"))
        h.update(header.encode("utf8") + b"\0")
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


@contextmanager
def model_source(checkpoint, backend, *, sha256, trust_checkpoint):
    """Run native imports and constructors on a private, authorized snapshot."""
    if type(trust_checkpoint) is not bool:
        raise ValueError("trust_checkpoint must be a boolean")
    if isinstance(checkpoint, torch.nn.Module):
        if sha256 is not None or trust_checkpoint:
            raise ValueError("sha256 and trust_checkpoint apply only to files")
        with torch.random.fork_rng(devices=[]), redirect_stdout(sys.stderr):
            module = deepcopy(checkpoint)
            yield module, _state_digest(module)
        return
    if isinstance(checkpoint, _File):
        if checkpoint.backend != backend:
            raise ValueError("inconsistent checkpoint backend")
        context = nullcontext(checkpoint)
    else:
        context = _snapshot(checkpoint, backend, sha256=sha256, trust_checkpoint=trust_checkpoint)
    with context as source, torch.random.fork_rng(devices=[]), redirect_stdout(sys.stderr):
        try:
            yield source, source.info["sha256"]
        except (pickle.UnpicklingError, EOFError, BadZipFile) as exc:
            raise ValueError(f"could not read a native {backend} checkpoint") from exc


def incoming_edges(sites):
    """Center first, one private sender slot for every edge, including self-images."""
    j = torch.arange(1, len(sites), device=sites.device)
    return torch.stack((torch.zeros_like(j), j))


class TrainedBackend:
    """A local model with fixed node attributes and native one-hop receiver steps."""

    name: str = ""
    model: torch.nn.Module
    sha256: str
    species: dict[int, int]
    cutoff: float
    depth: int
    packages: tuple[str, ...]
    pair_cutoffs = None  # optional table indexed by atomic numbers (center, neighbor)
    radial_cutoffs = ()  # additional masks applied inside a global radius graph
    requires_neighbors = False
    center_first = True
    # Native layerwise adapters support both projected rows and the graph
    # engine. A site energy callback needs only the latter.
    graph_only = False
    primitive_energy = None  # separate value for a local model returning one scalar
    affine = False
    field_program = None
    dependencies = ("e3nn",)

    def __init__(self, checkpoint, *, device, tile, row_batch=None, engine=None):
        if engine is None:
            engine = "projected" if self.name in ("mace", "sevennet", "nequip") else "auto"
        if engine not in ENGINES:
            raise ValueError(f"unknown engine {engine!r}, choose from {ENGINES}")
        if engine == "product" and self.name not in ("mace", "graph"):
            raise ValueError("product requires a polynomial MACE model")
        if self.graph_only and engine not in ("auto", "graph", "fields"):
            raise ValueError(f"{self.name} requires the graph engine")
        self.engine = engine
        self.source = {}
        if isinstance(checkpoint, _File):
            self.source = {
                "checkpoint_format": checkpoint.info["format"],
                "conversion": checkpoint.conversion,
            }
        elif isinstance(checkpoint, torch.nn.Module):
            self.source = {"checkpoint_format": "live"}
        self.digest_kind = "state_dict" if isinstance(checkpoint, torch.nn.Module) else "file"
        if isinstance(checkpoint, _File):
            if checkpoint.state is not None:
                self.digest_kind = "state_dict"
            elif checkpoint.info.get("sha256_kind") == "bundle":
                self.digest_kind = "bundle"
                self.source["weight_files"] = list(checkpoint.info["weight_files"])
        if type(tile) is not int or tile <= 0:
            raise ValueError("tile must be a positive integer")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA device")
        self.tile = tile
        if row_batch is not None and (type(row_batch) is not int or row_batch <= 0):
            raise ValueError("row_batch must be a positive image count or None")
        if (
            row_batch is not None
            and self.device.type != "cpu"
            and engine not in ("graph", "edge", "grouped")
        ):
            raise ValueError("explicit row_batch on auto or projected engines requires a CPU")
        self.row_batch = row_batch

    def _prepare(self, model, *, exported=False):
        """Finish architecture inspection and freeze the energy network."""
        if self.depth < 1 or not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("expected a local network with positive depth and cutoff")
        if not self.species or any(z < 1 or z > 118 or i < 0 for z, i in self.species.items()):
            raise ValueError("invalid atomic species map")
        # torch.export specializes the train/eval flag at capture time and
        # deliberately disallows eval() on the resulting GraphModule.
        if not exported:
            model.eval()
        self.model = model.double().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for key, value in self.model.state_dict().items():
            if (
                isinstance(value, torch.Tensor)
                and value.is_floating_point()
                and not torch.isfinite(value).all()
            ):
                raise ValueError(f"nonfinite checkpoint tensor {key}")

        if self.affine and self.engine in ("auto", "edge"):
            self._frozen = state_signature(self.model)
        elif self.engine == "edge":
            raise ValueError("edge requires a supported affine message network")
        if self.field_program and self.engine in ("auto", "fields"):
            self._field_state = state_signature(self.model)
        elif self.engine == "fields":
            raise ValueError("fields requires a local field program")

    def _support(self, crystal):
        missing = set(map(int, crystal.numbers)) - self.species.keys()
        if missing:
            raise ValueError(
                f"unsupported element(s) for {self.name}: atomic numbers {sorted(missing)}"
            )
        i, j, shift, gap = periodic_graph(
            crystal.to_ase(), self.cutoff, pair_cutoffs=self.pair_cutoffs
        )
        if self.radial_cutoffs:
            r = crystal.positions[j] - crystal.positions[i] + shift @ crystal.cell
            lengths = np.linalg.norm(r, axis=1)
            for cutoff in self.radial_cutoffs:
                gap = min(gap, float(np.min(abs(lengths - cutoff), initial=0.5)))
            if gap <= 1e-8:
                raise ValueError("neighbor at an internal radial cutoff")
        # The shared planner shifts the receiver relative to the sender.
        # Center-first native graphs shift the neighbor instead.
        if self.center_first:
            i, j, shift = j, i, -shift
        # With directed cutoffs a site can send to neighbors even if it
        # receives no messages. Keep its feature updates and its position.
        support = Support(
            len(crystal), i, j, shift, self.depth, allow_empty_receivers=not self.requires_neighbors
        )
        return support, gap

    def _details(self):
        raise NotImplementedError

    def _inputs(self, types):
        """Return fixed initial features and a differentiable one-receiver function."""
        raise NotImplementedError

    def _affine_steps(self, types):
        from ._portable import affine_steps

        return types, affine_steps(self)

    def _site_energies(self, types, edges, vectors, graph):
        # Only receivers leading to a root are needed at the next step.
        state, update = self._inputs(types)
        for k in range(1, self.depth + 1):
            level = self.depth - k
            receivers, stop = graph.counts[level], graph.stops[level + 1]
            state = update(
                k,
                slice(len(state)),
                state,
                vectors[:stop],
                edges[:, :stop].contiguous(),
                receivers,
            )
        return state.flatten()

    def describe(self):
        return dict(
            self._details(),
            **self.source,
            backend=f"mosaic.{self.name}",
            sha256=self.sha256,
            sha256_kind=self.digest_kind,
            cutoff_A=self.cutoff,
            layers=self.depth,
            atomic_numbers=sorted(self.species),
            type_indices={str(z): i for z, i in sorted(self.species.items())},
            parameters=sum(p.numel() for p in self.model.parameters()),
        )

    def _strategy(self, support):
        """Choose a tape before differentiation. A numerical failure is always an error."""
        mode = self.engine
        cpu = self.device.type == "cpu"
        auto = mode == "auto"
        details = {}
        if self.field_program and mode in ("auto", "fields"):
            intact = self._field_state is not None and self._field_state == state_signature(
                self.model
            )
            if not auto and not intact:
                raise ValueError("fields requires an unmodified model")
            if intact and (not auto or self._use_fields(support)):
                return None, {
                    "engine": "fields",
                    "derivative_batch": None,
                    "field_program": self.field_program,
                    "feature_batch": 32 if cpu else 64,
                    "engine_reason": "local partials shared across input images",
                }
        if self.graph_only:
            mode = "graph"
            details["engine_reason"] = "whole-graph energy"
        if (
            mode in ("auto", "edge")
            and self.affine
            and (self._frozen is None or self._frozen != state_signature(self.model))
        ):
            if mode == "edge":
                raise ValueError("edge requires an unmodified model")
            details["engine_reason"] = "modified or instrumented model"
            mode = "projected"

        # Small graphs can share a single tape across the primitive rows.
        # Bound exploration before allocating any translated model tensors.
        graph = None
        heavy = False
        if mode == "graph":
            graph = Neighborhood(support, induced=self.graph_only)
        if mode == "auto":
            parameters = sum(p.numel() for p in self.model.parameters())
            small = parameters < 50000
            # Even a few hundred translated bonds can require several
            # GiB of saved activations for a deep equivariant network.
            heavy = parameters > 20_000_000 and support.depth >= 5
            if (support.n <= 4 and (small or not cpu) and not heavy) or (
                support.n == 1 and support.degree <= 2 and support.depth <= 2
            ):
                try:
                    graph = Neighborhood(support, edge_limit=512 if small or not cpu else 256)
                    mode = "graph"
                    details["engine_reason"] = "small translated graph"
                except GraphLimit:
                    pass

        # The edge pullback transports the previous support through all
        # bonds. Limit its largest padded gather on large/irregular cells.
        previous = max(support.counts[-2])
        if mode == "auto":
            work = previous * len(support.src)
            # For small CUDA workloads batch the whole update, avoiding
            # the fixed cost of separate geometry and feature pullbacks.
            few = not cpu and support.n <= 8 and work <= 1024 and max(support.counts[-1]) <= 32
            if self.affine and support.degree and work <= 2**20 and not few:
                mode = "edge"
                details["engine_reason"] = "affine sender and local nonlinearity"
            else:
                mode = "grouped"
                details["engine_reason"] = "independent receiver groups"
        if mode == "grouped":
            slots = previous * (1 + support.degree)
            group = min(support.n, 8, max(1, 32768 // slots))
            if auto and group == 1 and support.n > 1:
                mode = "projected"
                details["engine_reason"] = "large sender gather"
            else:
                details["receiver_group"] = group

        if graph is not None:
            details.update(graph.cost())
        batch = self.row_batch
        if batch is None and mode == "edge":
            batch = 4 if cpu else 16
            if auto and previous > 64:
                batch = min(16 if cpu else 32, max(1, 4096 // (support.n + len(support.src))))
        if batch is None and heavy and mode == "grouped":
            limit = max(1, (64 if cpu else 256) // (group * (1 + support.degree)))
            batch = min(8 if cpu else 48, max(support.counts[-1]), limit)
        if auto and cpu and batch is None and not self.graph_only:
            if graph is not None:
                batch = min(support.n, 4)
            else:
                batch = min(4, max(1, 64 // (support.degree + 1)))
        if not cpu and batch is None:
            if graph is not None:
                # Small disjoint copies avoid vmap through a scripted
                # backward. Limit duplication of the translated tape.
                budget = 2048 // max(1, len(graph.edges), len(graph.atoms))
                if budget:
                    batch = min(support.n, 4, budget)
            elif auto and mode == "grouped":
                batch = min(16, max(1, 4096 // (slots * group)))
        if batch is not None:
            batch = min(self.tile, batch)
            if graph is not None:
                batch = min(batch, support.n)
                details["row_engine"] = "vmap" if cpu else "copies"
            elif mode == "grouped":
                details["row_engine"] = "vmap"
        return graph, dict(details, engine=mode, derivative_batch=batch)

    def plan(self, crystal: Crystal):
        support, gap = self._support(crystal)
        _, strategy = self._strategy(support)
        return dict(
            support.cost(), cutoff_gap_A_capped=gap, architecture=self.describe(), **strategy
        )

    def build(self, crystal: Crystal) -> IFCs:
        support, gap = self._support(crystal)
        types = torch.tensor([self.species[z] for z in crystal.numbers], device=self.device)
        meta = dict(
            self.describe(),
            versions={
                k: version(k)
                for k in (*self.packages, *self.dependencies, "torch", "ase", "matscipy")
            },
            device=str(self.device),
            tile=self.tile,
            cutoff_gap_A_capped=gap,
        )
        with default_dtype(torch.float64):
            graph, strategy = self._strategy(support)
            meta.update(strategy)
            # CUDA's profiling executor can fuse a scripted backward after
            # warm-up and request a storage pointer for a vmap BatchedTensor.
            # Run scripted batched derivatives through the ordinary executor.
            scripting = self.device.type == "cuda" and strategy["engine"] in (
                "edge",
                "grouped",
                "graph",
                "fields",
            )
            with torch.jit.optimized_execution(False) if scripting else nullcontext():
                return self._build_on_support(crystal, support, types, meta, graph)

    def _build_on_support(self, crystal, support, types, meta, graph):
        batch = meta["derivative_batch"]
        if meta["engine"] == "fields":
            return self._build_fields(crystal, support, types, meta)
        if graph is not None:
            return graph_response(
                crystal,
                support,
                graph,
                types,
                self._site_energies,
                meta,
                tile=self.tile,
                row_batch=batch,
                primitive=self.primitive_energy,
            )
        embedding, update = self._inputs(types)

        if meta["engine"] == "edge":
            from ._edge import edge_response

            return edge_response(
                crystal,
                support,
                embedding,
                update,
                self._affine_steps(types),
                meta,
                tile=self.tile,
                row_batch=batch,
            )

        if meta["engine"] == "grouped":
            from ._grouped import grouped_response

            return grouped_response(
                crystal,
                support,
                embedding,
                update,
                meta,
                tile=self.tile,
                row_batch=batch,
                group_size=meta["receiver_group"],
            )

        def step(k, sites, state, vectors):
            return update(k, sites, state, vectors, incoming_edges(sites), 1)[0]

        return image_response(
            crystal, support, embedding, step, meta, tile=self.tile, row_batch=batch
        )

    def _use_fields(self, support):
        if self.field_program in ("chgnet", "mattersim"):
            work = support.total[-1] * support.degree
            if self.device.type == "cpu":
                return work > 400
            return work > 1200
        return max(support.counts[-1]) > 192

    def _build_fields(self, crystal, support, types, meta):
        from ._field_programs import field_response

        return field_response(self, crystal, support, types, meta)


class ReceiverLayers(TrainedBackend):
    """A type embedding and one receiver module for each one-hop update."""

    def _inputs(self, types):
        def update(k, sites, state, vectors, edges, count):
            selected = types[sites]
            return self.steps[k - 1](selected, state, edges, vectors, selected[:count])

        return self.embedding(types), update
