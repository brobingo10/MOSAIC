"""One preflight boundary for full builds. No geometry survives a call."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from math import gcd

import numpy as np
import torch

from mosaic._strategy import select
from mosaic._trained import default_dtype, state_signature

from . import Unsupported
from .eligibility import (
    PROGRAMS,
    QUALIFIED,
    Program,
    check,
    environment,
    packed_layout,
    preserve_tace_graph,
)

# Limit additional CPU discovery and lifted work. This is a preference, not an RSS cap.
_CPU_WORK = 512 << 20


@dataclass
class Decision:
    describe: Callable
    run: Callable


def configure(net, mode, workspace, host):
    """Capture identity at loading, before callers have access to the adapter."""
    policy = Policy(mode, workspace, host)
    if net.name in QUALIFIED:
        if net.name == "tace" or (mode in ("rows", "cover") and net._frozen is None):
            net._frozen = state_signature(net.model)
        net._restored = environment(net)
    if mode != "off" and (
        mode != "auto"
        or policy.limited
        or (
            net.name in QUALIFIED
            and getattr(net, "engine", "auto") == "auto"
            and getattr(net, "row_batch", None) is None
            and not getattr(net, "mace_fast", False)
            and getattr(net, "convention", "native") == "native"
        )
    ):
        net._policy = policy


def _baseline(net, c, support, reason):
    def describe():
        return dict(net._baseline_plan(c, support), acceleration_fallback=reason)

    def run():
        fc = net._baseline_build(c, support)
        fc.metadata["acceleration_fallback"] = reason
        return fc

    return Decision(describe, run)


def _cpu_decision(net, c, support, route, call, **details):
    from .cpu import team_sizes

    p, gap = support
    info = dict(engine=route, cutoff_gap_A_capped=gap, **details)
    if any(
        key in details
        for key in (
            "edge_derivatives",
            "symmetry_method",
            "fused_scatter",
            "active_endpoints",
            "receiver_index",
        )
    ):
        info["cpu_threads"] = torch.get_num_threads()

    def describe():
        return dict(
            p.cost(2304 if net.name == "tace" else None), architecture=net.describe(), **info
        )

    def run():
        packages = ("tace", "e3nn") if net.name == "tace" else (*net.packages, *net.dependencies)
        meta = dict(
            net.describe(),
            versions={k: version(k) for k in (*packages, "torch", "ase", "matscipy")},
            tile=net.tile,
            device=str(net.device),
            dtype="float64",
            **info,
        )
        with default_dtype(torch.float64), team_sizes() as sizes:
            fc = call(meta)
        if sizes:
            fc.metadata["native_threads"] = max(sizes)
        return fc

    return Decision(describe, run)


def _work(p, width):
    cells = 9 * p.n * p.n * p.size
    rows = p.n * max(p.counts[-1])
    return 8 * (3 * cells + 3 * width * (6 * rows + 4 * len(p.src) * p.depth))


def _action(net, c, p):
    from .certify import angular_law
    from .symmetry import Group

    program = PROGRAMS[net.name]
    kind = "metric" if program in (Program.FILTER, Program.FIELDS) else angular_law(net)
    group = Group(c, kind)
    if group.order == 1:
        raise Unsupported("no reducing point action")
    if program in (Program.ANGULAR, Program.DENSITY):
        group, maps, _ = group.evaluated_edges(c, p)
        return group, maps
    return group, group.edge_permutations(p)


def _group_info(group):
    if group is None:
        return {}
    return {"law": group.kind, "group": group.order, "orbit_sites": len(group.rep)}


def _prefer_receiver_maps(steps, active):
    """Bulk gathers paid off with narrow active inputs and receiver division."""
    from .endpoints import angular

    return active and angular(steps[-1]).denominator is not None


def _prefer_active(p, width):
    # The narrow and fixed-width transports have their own layout, incidence
    # and memory checks. Both normalization conventions have CPU evidence.
    return p.depth == 2 and width <= 320


def _cpu(net, c, support, mode):
    from .angular import hidden_layout
    from .cover import check_cover, lift

    p, _ = support
    auto = mode == "auto"
    program = PROGRAMS[net.name]
    # Translation is a quotient of the complete objective. Re-plan the
    # primitive afresh. A strict cover uses the generic primitive calculation.
    if mode == "cover" or (
        auto and p.n > 1 and gcd(*map(int, np.unique(c.numbers, return_counts=True)[1])) > 1
    ):
        try:
            cv, little = check_cover(
                c,
                p,
                net._support,
                work_bytes=_CPU_WORK,
                verify_vectors=program is Program.ANGULAR,
            )
        except Unsupported:
            if not auto:
                raise
        else:
            if program is Program.ACE:
                preserve_tace_graph(net, c, p)
            child = (
                net._policy.resolve(net, little)
                if auto
                else _baseline(net, little, None, "explicit cover")
            )
            return _cpu_decision(
                net,
                c,
                support,
                "cover",
                lambda meta: lift(c, p, meta, cv, child.run()),
                period=cv.m,
                primitive_n=cv.n,
                subengine=child.describe()["engine"],
            )

    if mode == "rows":
        # Rows differentiate the native objective. Only certify the actual
        # representation and group action, independently of the split tape.
        if program is Program.DENSITY:
            from mosaic._omat import head_limit

            reason = head_limit(net)
            if reason:
                raise Unsupported(reason)

        from mosaic._graph import GraphLimit, Neighborhood

        from .rows import graph_rows

        if program is Program.ACE:
            raise Unsupported("use the dedicated TACE point lift")
        group, _ = _action(net, c, p)
        try:
            graph = Neighborhood(p, induced=net.graph_only, edge_limit=4096)
        except GraphLimit as exc:
            raise Unsupported("translated graph budget") from exc
        batch = min(net.tile, net.row_batch or 1)
        types = torch.tensor([net.species[z] for z in c.numbers], device=net.device)
        return _cpu_decision(
            net,
            c,
            support,
            "rows",
            lambda meta: graph_rows(net, c, p, types, meta, graph, group, batch=batch),
            probe_batch=batch,
            **_group_info(group),
        )

    # Mixed isolated/connected cells are valid in a scalar graph and an
    # exact translation cover. The local edge tapes require nonempty rows.
    if not all(map(len, p.edges)):
        raise Unsupported("empty receiver")
    if program is Program.DENSITY:
        if not auto:
            raise Unsupported("retain the native polynomial kernel")
        from mosaic import _omat

        from . import mace_edges, mace_symmetry

        reason = _omat.ineligible(net, p)
        if reason:
            raise Unsupported(reason)
        classic = _omat.classic_layout(net.model)
        method = mace_symmetry.prefer(p) if classic else None
        if method:
            from .mace_links import build

            try:
                s = mace_symmetry.prepare(net, c, p, method)
            except Unsupported:
                # The independent full-list split requires no symmetry.
                pass
            else:
                return _cpu_decision(
                    net,
                    c,
                    support,
                    "omat",
                    partial(build, net, c, p, s, method),
                    symmetry_method=method,
                    orbit_edges=len(s.rep),
                    signed_work=mace_symmetry.work(p, s),
                    representative_derivatives="angular-radial" if s.split else "joint",
                    derivative_batch=None,
                    engine_reason="two-stage density MACE product layout",
                    **_group_info(s.g),
                )

        split, site_batches, details = mace_edges.select(net, p, c.numbers)

        def build_mace(meta):
            types = torch.tensor([net.species[z] for z in c.numbers], device=net.device)
            return _omat.build(net, c, p, types, meta, split=split, site_batches=site_batches)

        return _cpu_decision(
            net,
            c,
            support,
            "omat" if classic else "product",
            build_mace,
            derivative_batch=None,
            engine_reason="two-stage MACE product layout",
            **details,
        )
    if program is Program.FIELDS or (mode == "invariant" and program is Program.FILTER):
        if mode not in ("auto", "invariant", "paired"):
            raise Unsupported("requires an invariant field program")
        from .invariants import ScalarTape
        from .programs import invariant_response

        if _work(p, 512) > _CPU_WORK:
            raise Unsupported("invariant work estimate")
        group, maps = _action(net, c, p)
        pairs = sum(len(row) * (len(row) - 1) for row in p.edges)
        if _work(p, 512) + 96 * group.order * (len(p.src) + pairs) > _CPU_WORK:
            raise Unsupported("angular indexing estimate")
        if auto and (
            max(p.counts[-1]) <= 8
            or (len(group.rep) == p.n and 2 * len(np.unique(maps.min(0))) >= len(p.src))
        ):
            raise Unsupported("weak field reduction")
        types = torch.tensor([net.species[z] for z in c.numbers], device=net.device)
        tape = ScalarTape(
            c,
            p,
            types,
            group,
            maps,
            net.angle_cutoff,
            reuse=True,
            product_budget=_CPU_WORK if mode == "paired" else 0,
        )
        if net.name == "mattersim":
            tape.check_clamp()
        return _cpu_decision(
            net,
            c,
            support,
            "invariant",
            lambda meta: invariant_response(net, c, meta, tape),
            **_group_info(group),
        )
    if mode not in ("auto", "joint", "point", "packed", "paired"):
        raise Unsupported("requires an affine or TACE route")
    tace = program is Program.ACE
    packed = False
    fused = False
    active = False
    fusion = {}
    index = None
    if tace:
        if mode == "packed" or _work(p, 2304) > _CPU_WORK:
            raise Unsupported("dedicated TACE layout or work estimate")
    else:
        if auto and select(net, p).engine == "graph":
            raise Unsupported("retain small translated graph")
        steps = net._message_steps()
        widths = [
            h.dim if (h := hidden_layout(s)) is not None else s.sender.in_features
            for s in steps[:-1]
        ]
        width = max(widths, default=1)
        charge = _work(p, width)
        if auto and program is Program.ANGULAR and _prefer_active(p, width):
            from .endpoints import angular
            from .nequip_cpu import eligible, narrow, packet, work

            if width == 320 and eligible(steps, p):
                fused_charge = work(steps, p)
                if fused_charge <= _CPU_WORK:
                    charge = fused_charge
                    fused = True
                    fusion.update(
                        fused_scatter=True,
                        fused_work_bytes=charge,
                        fused_packet_sites=packet(p, angular(steps[1]).down.irreps_out.dim),
                    )
            if not fused and narrow(steps, p, width):
                active = True
                fusion.update(active_endpoints=True)
        if charge > _CPU_WORK:
            raise Unsupported("affine work estimate")
        if auto and p.depth >= 2 and _prefer_receiver_maps(steps, active):
            from . import receivers

            try:
                host, use_dense = receivers.choice(
                    p, cpu=True, limit=min(receivers._HOST, _CPU_WORK - charge)
                )
            except Unsupported as exc:
                fusion.update(receiver_reason=str(exc))
            else:
                index = partial(receivers.Index, use_dense=use_dense)
                fusion.update(
                    receiver_index="dense" if use_dense else "sorted",
                    receiver_host_bytes=host,
                )
        packed = mode != "joint" and not (auto and width <= 320 and p.depth <= 3)
        if packed:
            try:
                packed_layout(steps)
            except Unsupported:
                if not auto:
                    raise
                packed = False
    group = None
    if mode in ("point", "paired") or (
        auto and (tace or (packed and (max(p.counts[-1]) >= 32 or p.total[-1] >= 64)))
    ):
        try:
            group, _ = _action(net, c, p)
        except Unsupported:
            if not auto:
                raise
    # A full-list packed transport can use active endpoints without
    # triggering the separate point-group search for wider models.
    packed = packed or fused or active
    products = None
    if mode == "paired":
        from .twosided import Products

        products = Products("pair", _CPU_WORK)

    def execute(meta):
        if products:
            meta.update(products=products.log)
        if tace:
            from .tace import response

            return response(net, c, p, meta, group, products)
        from .affine import response

        types = torch.tensor([net.species[z] for z in c.numbers], device=net.device)
        return response(
            net,
            c,
            p,
            types,
            meta,
            group,
            packed=packed,
            fused=fused,
            active=active,
            index=index,
            products=products,
        )

    route = "point" if group is not None else "packed" if packed else "joint"
    if products:
        route = "paired"
    return _cpu_decision(net, c, support, route, execute, **_group_info(group), **fusion)


@dataclass(frozen=True)
class Policy:
    mode: str
    workspace: int | None
    host: int | None

    @property
    def limited(self):
        return self.workspace is not None or self.host is not None

    def resolve(self, net, crystal):
        support = None
        try:
            # This v0.6.1 small-graph case can never benefit from a
            # translation quotient or the full-list transport. Avoid two
            # additional model traversals before its ordinary engine check.
            if (
                self.mode == "auto"
                and not self.limited
                and net.name == "nequip"
                and net.depth == 2
                and len(crystal) == 1
            ):
                support = net._support(crystal)
                if support[0].degree <= 2:
                    return _baseline(net, crystal, support, "retain small translated graph")
            check(net, mode=self.mode)
            if support is None:
                support = net._support(crystal)
            p, _ = support
            if not p.degree:
                raise Unsupported("empty graph")
            if net.device.type == "cpu":
                if self.mode == "cuda" or self.limited:
                    raise Unsupported(
                        "CUDA device required. Select device='cuda' (CLI --device cuda) "
                        "or remove CUDA-specific settings for CPU."
                    )
                with default_dtype(torch.float64):
                    return _cpu(net, crystal, support, self.mode)
            if self.mode not in ("auto", "cuda"):
                raise Unsupported("use full-list CUDA transport on GPU")
            from mosaic.gpu import Unavailable
            from mosaic.gpu._build import Planner

            planner = Planner(net, self.mode, self.workspace, self.host)
            try:
                # Driver modules and scratch are bound to the active context.
                # An indexed model can live on a different GPU from the caller.
                with torch.cuda.device(net.device):
                    q = planner.prepare(support, crystal=crystal)
            except Unavailable as exc:
                raise Unsupported(str(exc)) from exc

            def run_cuda():
                with torch.cuda.device(net.device):
                    return planner.execute(crystal, q)

            return Decision(
                lambda: dict(p.cost(), architecture=net.describe(), **q.details),
                run_cuda,
            )
        except Unsupported as exc:
            if self.mode != "auto":
                raise
            if self.limited:
                raise MemoryError(f"unpriced fallback under explicit limits: {exc}") from exc
            return _baseline(net, crystal, support, str(exc))
