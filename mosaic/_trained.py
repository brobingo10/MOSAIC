"""Shared model preparation and periodic support for local PyTorch adapters."""

import math
from contextlib import contextmanager
from importlib.metadata import version
from itertools import chain
from threading import Condition, get_ident

import numpy as np
import torch

from ._engines import differentiate
from ._strategy import requested_engine, requires_signature, select
from ._support import Support, periodic_graph
from ._weights import provenance
from .backends import _record_execution
from .ifc import Crystal, IFCs

# The PyTorch default dtype is process-wide. Concurrent FP64 plans and
# builds can share it, but only the last user may restore the old default.
_dtype_changed = Condition()
_dtype_users = {}
_INACTIVE = object()
_original_dtype = None


def _switch_dtype(owner, dtype):
    global _original_dtype
    with _dtype_changed:
        # Suspend a nested caller's old claim before waiting for a different
        # dtype. A second nested caller must be able to do the same.
        if _dtype_users.pop(owner, None) is not None and not _dtype_users:
            torch.set_default_dtype(_original_dtype)
            _dtype_changed.notify_all()
        if dtype is not _INACTIVE:
            _dtype_changed.wait_for(lambda: not _dtype_users or torch.get_default_dtype() == dtype)
            if not _dtype_users:
                _original_dtype = torch.get_default_dtype()
                torch.set_default_dtype(dtype)
            _dtype_users[owner] = dtype


@contextmanager
def default_dtype(dtype):
    owner = get_ident()
    with _dtype_changed:
        previous = _dtype_users.get(owner, _INACTIVE)
    if previous is dtype:
        yield
        return
    try:
        _switch_dtype(owner, dtype)
        yield
    finally:
        _switch_dtype(owner, previous)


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
        # TorchScript caches its bound method on first use. That is
        # bookkeeping, not an instance-level replacement of the operator.
        forward = vars(module).get("forward")
        if isinstance(forward, torch.ScriptMethod):
            forward = None
        modules.append((type(module), id(module), id(forward)))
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


class TrainedBackend:
    """A local model with fixed node attributes and native one-hop receiver steps."""

    name: str = ""
    _policy = None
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
    product_layout = None
    angle_cutoff = None
    max_neighbors = None
    neighbor_limit_name = "max_neighbors"
    dependencies = ("e3nn",)

    def __init__(self, checkpoint, *, device, tile, row_batch=None, engine=None):
        self.engine = requested_engine(self, engine)
        self.source, self.digest_kind = provenance(checkpoint)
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
            and self.engine not in ("graph", "edge", "grouped")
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

        if self.name in ("nequip", "sevennet", "mace", "chgnet", "mattersim"):
            from ._accelerate.operators import inspect_native

            inspect_native(self)
        self._frozen = state_signature(self.model) if requires_signature(self) else None

    def _intact(self):
        return self._frozen is not None and self._frozen == state_signature(self.model)

    def _support(self, crystal):
        missing = set(map(int, crystal.numbers)) - self.species.keys()
        if missing:
            raise ValueError(
                f"unsupported element(s) for {self.name}: atomic numbers {sorted(missing)}. "
                "Check the structure and the model's atomic_numbers in 'mosaic describe'."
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
        if self.max_neighbors is not None and support.degree > self.max_neighbors:
            raise ValueError(f"{self.neighbor_limit_name} would truncate the periodic radius graph")
        if self.angle_cutoff is not None:
            from ._bonds import bond_gap

            gap = bond_gap(crystal, support, gap, self.angle_cutoff)
        return support, gap

    def _details(self):
        raise NotImplementedError

    def _inputs(self, types):
        """Return fixed initial features and a differentiable one-receiver function."""
        raise NotImplementedError

    def _affine_steps(self, types):
        return types, self._message_steps()

    def _message_steps(self):
        """Native affine adapters share these pre/finish modules with the exporter."""
        raise NotImplementedError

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

    def plan(self, crystal: Crystal):
        if self._policy is not None:
            info = self._policy.resolve(self, crystal).describe()
        else:
            info = self._baseline_plan(crystal)
        return _record_execution(self, info)

    def _baseline_plan(self, crystal, prepared=None):
        support, gap = prepared or self._support(crystal)
        strategy = select(self, support)
        return dict(
            support.cost(),
            cutoff_gap_A_capped=gap,
            architecture=self.describe(),
            **strategy.metadata(),
        )

    def build(self, crystal: Crystal) -> IFCs:
        if self._policy is not None:
            fc = self._policy.resolve(self, crystal).run()
        else:
            fc = self._baseline_build(crystal)
        _record_execution(self, fc.metadata)
        return fc

    def _baseline_build(self, crystal, prepared=None):
        support, gap = prepared or self._support(crystal)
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
            strategy = select(self, support)
            return differentiate(self, crystal, support, types, meta, strategy)


class BondEnergy(TrainedBackend):
    """Whole-graph energy with an angle graph over pairs of short bonds."""

    graph_only = True

    def _site_energies(self, types, edges, vectors, graph):
        from ._bonds import bond_inputs

        bonds = bond_inputs(graph.links, vectors, self.angle_cutoff)
        return self._evaluate(types, edges, vectors, *bonds)[: graph.roots]


class ReceiverLayers(TrainedBackend):
    """A type embedding and one receiver module for each one-hop update."""

    def _inputs(self, types):
        def update(k, sites, state, vectors, edges, count):
            selected = types[sites]
            return self.steps[k - 1](selected, state, edges, vectors, selected[:count])

        return self.embedding(types), update
