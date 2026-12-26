"""Choose the differentiation tape and its row budget before building any derivatives."""

from dataclasses import dataclass

from ._graph import GraphLimit, Neighborhood
from ._registry import ADAPTERS, ENGINES


@dataclass
class Strategy:
    """A selected engine and any translated graph already built during planning."""

    engine: str
    details: dict
    graph: Neighborhood | None = None
    batch: int | None = None

    def metadata(self):
        return dict(self.details, engine=self.engine, derivative_batch=self.batch)


def requested_engine(backend, engine):
    """Validate explicit choices that can be checked before opening the model."""
    if engine is None:
        adapter = ADAPTERS.get(backend.name)
        engine = adapter.default_engine if adapter else "auto"
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}, choose from {ENGINES}")
    if engine == "product" and backend.name not in ("mace", "graph"):
        raise ValueError("product requires a polynomial MACE model")
    if backend.graph_only and engine not in ("auto", "graph", "fields"):
        raise ValueError(f"{backend.name} requires the graph engine")
    return engine


def _try_products(backend):
    # mace_fast is the legacy opt-in with projected fallback.
    return backend.product_layout and (
        backend.engine in ("auto", "product") or getattr(backend, "mace_fast", False)
    )


def requires_signature(backend):
    """Check loaded capabilities and guard tapes that rely on an unchanged model."""
    mode = backend.engine
    if mode == "edge" and not backend.affine:
        raise ValueError("edge requires a supported affine message network")
    if mode == "fields" and not backend.field_program:
        raise ValueError("fields requires a local field program")
    return bool(
        _try_products(backend)
        or (backend.affine and mode in ("auto", "edge"))
        or (backend.field_program and mode in ("auto", "fields"))
    )


def _prefer_fields(program, support, cpu):
    if program in ("chgnet", "mattersim"):
        work = support.total[-1] * support.degree
        return work > (400 if cpu else 1200)
    return max(support.counts[-1]) > 192


def _small_graph(support, parameters, cpu, heavy):
    """Bound exploration before allocating translated model tensors."""
    small = parameters < 50000
    if (support.n <= 4 and (small or not cpu) and not heavy) or (
        support.n == 1 and support.degree <= 2 and support.depth <= 2
    ):
        try:
            return Neighborhood(support, edge_limit=512 if small or not cpu else 256)
        except GraphLimit:
            pass
    return None


def _receiver_engine(backend, support, cpu):
    # Limit the padded sender gather. For small CUDA workloads, keep
    # the geometry and feature pullbacks in the same batched update.
    work = max(support.counts[-2]) * len(support.src)
    few = not cpu and support.n <= 8 and work <= 1024 and max(support.counts[-1]) <= 32
    if backend.affine and support.degree and work <= 2**20 and not few:
        return "edge", "affine sender and local nonlinearity"
    return "grouped", "independent receiver groups"


def _row_batch(backend, support, strategy, heavy):
    """Apply the original allocation budgets in image rows, capped by the tile."""
    cpu = backend.device.type == "cpu"
    auto = backend.engine == "auto"
    mode, graph = strategy.engine, strategy.graph
    batch = backend.row_batch
    if batch is None and mode == "edge":
        batch = 4 if cpu else 16
        if auto and max(support.counts[-2]) > 64:
            batch = min(16 if cpu else 32, max(1, 4096 // (support.n + len(support.src))))
    if batch is None and mode == "grouped":
        group = strategy.details["receiver_group"]
        if heavy:
            limit = max(1, (64 if cpu else 256) // (group * (1 + support.degree)))
            batch = min(8 if cpu else 48, max(support.counts[-1]), limit)
        elif auto and not cpu:
            slots = max(support.counts[-2]) * (1 + support.degree)
            batch = min(16, max(1, 4096 // (slots * group)))
    if auto and cpu and batch is None and not backend.graph_only:
        if graph is not None:
            batch = min(support.n, 4)
        else:
            batch = min(4, max(1, 64 // (support.degree + 1)))
    if not cpu and batch is None and graph is not None:
        # Small disjoint copies avoid vmap through a scripted backward.
        budget = 2048 // max(1, len(graph.edges), len(graph.atoms))
        if budget:
            batch = min(support.n, 4, budget)
    if batch is not None:
        batch = min(backend.tile, batch)
        if graph is not None:
            batch = min(batch, support.n)
    return batch


def select(backend, support):
    """Resolve specializations first. Only eligibility failures allow fallback."""
    mode = backend.engine
    auto = mode == "auto"
    cpu = backend.device.type == "cpu"
    details = {}
    if _try_products(backend):
        from ._omat import select_product

        engine, reason = select_product(backend, support)
        if engine:
            return Strategy(engine, {"engine_reason": reason})
        if mode == "product":
            raise ValueError(f"unsupported product engine: {reason}")
        details.update(mace_engine="generic", mace_fallback=reason)

    if backend.field_program and mode in ("auto", "fields"):
        intact = backend._intact()
        if not auto and not intact:
            raise ValueError("fields requires an unmodified model")
        if intact and (not auto or _prefer_fields(backend.field_program, support, cpu)):
            return Strategy(
                "fields",
                {
                    "field_program": backend.field_program,
                    "feature_batch": 32 if cpu else 64,
                    "engine_reason": "local partials shared across input images",
                },
            )

    if backend.graph_only:
        mode = "graph"
        details["engine_reason"] = "whole-graph energy"
    if mode in ("auto", "edge") and backend.affine and not backend._intact():
        if mode == "edge":
            raise ValueError("edge requires an unmodified model")
        details["engine_reason"] = "modified or instrumented model"
        mode = "projected"

    graph = None
    heavy = False
    if mode == "graph":
        graph = Neighborhood(support, induced=backend.graph_only)
    elif mode == "auto":
        parameters = sum(p.numel() for p in backend.model.parameters())
        heavy = parameters > 20_000_000 and support.depth >= 5
        graph = _small_graph(support, parameters, cpu, heavy)
        if graph is not None:
            mode = "graph"
            details["engine_reason"] = "small translated graph"
        else:
            mode, details["engine_reason"] = _receiver_engine(backend, support, cpu)
    if mode == "grouped":
        slots = max(support.counts[-2]) * (1 + support.degree)
        group = min(support.n, 8, max(1, 32768 // slots))
        if auto and group == 1 and support.n > 1:
            mode = "projected"
            details["engine_reason"] = "large sender gather"
        else:
            details["receiver_group"] = group
    if graph is not None:
        details.update(graph.cost())
    strategy = Strategy(mode, details, graph)
    strategy.batch = _row_batch(backend, support, strategy, heavy)
    if strategy.batch is not None:
        if graph is not None:
            details["row_engine"] = "vmap" if cpu else "copies"
        elif mode == "grouped":
            details["row_engine"] = "vmap"
    return strategy
