"""Execute a selected differentiation strategy. Never retry a failed derivative."""

from contextlib import nullcontext

import torch

from ._graph import graph_response
from ._response import image_response
from ._strategy import Strategy


def differentiate(backend, crystal, support, types, meta, strategy: Strategy):
    meta.update(strategy.metadata())
    # CUDA's profiling executor can fuse scripted backwards after warm-up
    # and request a storage pointer for a vmap BatchedTensor.
    scripted = backend.device.type == "cuda" and strategy.engine in (
        "edge",
        "grouped",
        "graph",
        "fields",
    )
    with torch.jit.optimized_execution(False) if scripted else nullcontext():
        return _run(backend, crystal, support, types, meta, strategy)


def _run(backend, crystal, support, types, meta, strategy):
    engine = strategy.engine
    if engine in ("omat", "product"):
        from . import _omat

        return _omat.build(backend, crystal, support, types, meta)
    if engine == "fields":
        from ._field_programs import field_response

        return field_response(backend, crystal, support, types, meta)

    options = {"tile": backend.tile, "row_batch": strategy.batch}
    if engine == "graph":
        return graph_response(
            crystal,
            support,
            strategy.graph,
            types,
            backend._site_energies,
            meta,
            primitive=backend.primitive_energy,
            **options,
        )

    embedding, update = backend._inputs(types)
    if engine == "edge":
        from ._edge import edge_response

        return edge_response(
            crystal, support, embedding, update, backend._affine_steps(types), meta, **options
        )
    if engine == "grouped":
        from ._grouped import grouped_response

        return grouped_response(
            crystal,
            support,
            embedding,
            update,
            meta,
            group_size=strategy.details["receiver_group"],
            **options,
        )
    if engine != "projected":
        raise ValueError(f"unknown differentiation engine {engine!r}")

    def step(k, sites, state, vectors):
        # Center first, one private sender slot per edge, including self-images.
        senders = torch.arange(1, len(sites), device=sites.device)
        edges = torch.stack((torch.zeros_like(senders), senders))
        return update(k, sites, state, vectors, edges, 1)[0]

    return image_response(crystal, support, embedding, step, meta, **options)
