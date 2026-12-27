"""Shape and liveness estimates for the full-list CUDA paths.

The explicit array counts are in bytes. Autograd and BLAS workspaces are
backend-dependent estimates, never an allocator guarantee. The user-facing
budget excludes allocations already live at the start of a build.
"""

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

MIB = 1 << 20


@dataclass(frozen=True)
class Schedule:
    tile: int
    angular_rows: int
    edge_slab: int
    return_bytes: int


def available(device):
    """Keep headroom on both the physical GPU and PyTorch allocator."""
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    cached = max(0, torch.cuda.memory_reserved(device) - allocated)
    capacity = int(total * torch.cuda.get_per_process_memory_fraction(device))
    return max(0, int(0.85 * min(free + cached, capacity - allocated)) - (64 << 20))


def _affine(p, ops, s):
    n, e = p.n, len(p.src)
    # J in raw message space. B in unprojected sender space, except layer 1.
    tape = 0
    dims = []
    for k, op in enumerate(ops, 1):
        ang = op.angular
        down = op.down if op.nequip else op.post
        z = down.irreps_out.dim
        d = op.up.irreps_in.dim if k > 1 else 0
        dnext = ops[k].up.irreps_in.dim if k < p.depth else 0
        tape += e * (24 * (ang.fout + d) + 8 * ang.nw)
        dims.append((ang, z, d, dnext))
    extra = overlap = links = peak = 0
    for k, (a, z, d, dnext) in enumerate(dims, 1):
        w = max(p.counts[k])
        v = max(p.counts[k - 1]) if k > 1 else 0
        u = n * w
        count = int(np.asarray(p.counts[k - 1])[p.src].sum()) if k > 1 else 0
        links = max(links, 12 * count + 4 * (u + 1) + 16 * (e + u))
        # At most one sender lift and one raw angular tile. Fixed first
        # layer uses the entire first shell, with no sender input or probes.
        raw = 24 * (u if k == 1 else min(u, s.angular_rows)) * a.fout
        x = 24 * n * v * (d + a.fin)
        gate = 24 * n * (v * d + w * (z + dnext))
        gram = 72 * n * min(w, s.tile) * w
        vjp = 24 * n * min(w, s.tile) * (4 * z + 2 * dnext)
        extra = max(extra, raw, gram)
        overlap = max(overlap, gate)
        # HVP internals may keep the incoming seed and a reshaped
        # output live. Include the native angular response and basis
        # while probing. No per-link feature matrix is allocated.
        basis = e * 8 * (576 if a.scalar else a.nbasis)
        probe = min(32 * MIB, e * 8 * (a.probes * a.fout + a.nw)) if k > 1 else 0
        direct = 24 * e * z if k > 1 and u > s.angular_rows else 0
        peak = max(
            peak, raw + x + 24 * u * z + basis + direct, x + probe + basis, gate + gram + vjp
        )
    # Include independent cotangents, shared radial graph and three
    # component VJPs. Fixed overhead includes small-workspace library calls.
    joint = 28 * MIB + int(4.0 * tape) + n * 128 * 1024
    lift = tape + links + peak + 24 * MIB  # shared BLAS workspace and transient VJP storage
    return joint, lift, overlap, extra, links


def _tace(p, s):
    e, n = len(p.src), p.n
    # J,D,raw weights, mixed B plus the per-site ACE Jacobians/curvatures.
    stored = e * (5 * (24 * 2689 + 8 * 2688) + 4 * 24 * 2304) + n * 5 * 4 * MIB
    joint = stored + 96 * MIB + min(e, s.edge_slab) * 6 * MIB
    peak = history = scratch = links = 0
    for k in range(1, 6):
        w = max(p.counts[k])
        old = 0 if k == 1 else 24 * p.total[k - 1] * 2304
        # Old skip aliases the next sender. At the terminal layer it is narrow.
        nxt = 24 * (p.total[k] * 2304 if k < 5 else p.total[4] * 64)
        skip = 24 * (p.total[k + 1] * 2304 if k < 4 else p.total[k] * 64 if k == 4 else 0)
        factors = 2 * 24 * w * 3168
        raw = 24 * min(w, s.tile) * 16768 if k > 1 else 0
        gram = 72 * min(w, s.tile) * w
        work = max(raw * 3, raw + gram)
        route = 12 * max(len(row) for row in p.edges) * max(p.counts[k - 1])
        history = max(history, old + nxt + skip)
        links = max(links, route)
        scratch = max(scratch, work)
        peak = max(peak, old + nxt + skip + factors + work + route + stored * (6 - k) // 5)
    return joint, peak, history, scratch, links


def _omat(p, s):
    n, e = p.n, len(p.src)
    w = max(p.counts[-1])
    edges = e * 24 * (2048 + 5120 + 512)
    # Two retained cubic polynomials and the primal/three geometry VJPs.
    joint = 48 * MIB + e * 768 * 1024 + n * 12 * MIB
    history = 24 * p.total[1] * 1024
    scratch = 24 * w * (5120 + 4 * 2048) + 72 * w * min(w, s.tile)
    links = 12 * int(np.asarray(p.counts[1])[p.src].sum())
    return joint, edges + history + scratch + links, history, scratch, links


def host_table_bytes(p):
    """Worst-case dense IFC output and validation arrays on the host.

    Includes sorted and incoming B, two temporary reciprocity tiles and
    O(slabs) metadata. Excludes the loaded backend and CPU Support graph.
    """
    table = 72 * p.length
    validation = 72 * min(64, p.size) * p.n**2
    return 2 * table + max(table // 8, 2 * validation) + 192 * p.size


def estimate(p, kind, ops, s):
    """Estimates for one execution. Do not sum disjoint high-water marks."""
    if kind == "tace":
        joint, lift, history, scratch, links = _tace(p, s)
    elif kind == "mace":
        joint, lift, history, scratch, links = _omat(p, s)
    else:
        joint, lift, history, scratch, links = _affine(p, ops, s)
    grid = 72 * p.length
    output = (
        grid * 4
        if grid <= min(s.return_bytes, 2 * MIB)
        else min(grid, max(s.return_bytes, 72 * p.n**2)) + 12 * p.size
    )
    phases = {"geometry": joint, "transport": grid + lift, "finalize": grid + output}
    high = max(phases.values())
    return {
        "grid_bytes": grid,
        "host_table_bytes": host_table_bytes(p),
        "history_bytes": history,
        "tile_bytes": scratch,
        "route_bytes": links,
        "phase_estimates": phases,
        "estimate_bytes": high,
        "admission_bytes": int(high * 1.20) + 8 * MIB,
    }


def options(p, b, ops):
    """Successively smaller schedules, including the minimum useful allocation."""
    n = p.n
    if max(p.counts[-1]) > 2**30 or n > 65535:
        raise MemoryError("image dimensions exceed kernel range")
    tile = min(b.tile, 128 if b.name != "mace" else 256, max(p.counts[-1]))
    is_affine = b.name in ("nequip", "sevennet")
    if is_affine:
        tile = min(tile, max(1, 4096 // n))
    cap = 64 * MIB
    width = max((op.angular.fout for op in ops[1:]), default=1) if is_affine else 1
    rows = min(max(p.counts[-1]) * n, max(1, cap // (24 * width))) if is_affine else tile
    slab = min(128, len(p.src)) if b.name == "tace" else len(p.src)
    s = Schedule(tile, rows, slab, 32 * MIB)
    while True:
        yield s, estimate(p, b.name, ops, s)
        smaller = Schedule(
            max(1, s.tile // 2),
            max(1, s.angular_rows // 2),
            max(1, s.edge_slab // 2) if b.name == "tace" else s.edge_slab,
            max(MIB, s.return_bytes // 2),
        )
        if smaller == s:
            return
        s = smaller


def select(p, b, ops, budget):
    """Prefer full tiles. Recover unrelated phase widths after any reduction."""
    previous = []
    for s, mem in options(p, b, ops):
        if mem["admission_bytes"] > budget:
            previous.append(s)
            continue
        # Changing geometry slab size need not force one-row Gram tiles.
        # Each candidate must still pass the complete live-byte test.
        knobs = ["tile", "return_bytes"]
        if b.name == "tace":
            knobs.append("edge_slab")
        if b.name in ("nequip", "sevennet"):
            knobs.append("angular_rows")
        for key in knobs:
            seen = set()
            for large in previous:
                value = getattr(large, key)
                if value in seen or value <= getattr(s, key):
                    continue
                seen.add(value)
                trial = replace(s, **{key: value})
                if key == "tile" and b.name in ("tace", "mace"):
                    trial = replace(trial, angular_rows=value)
                cost = estimate(p, b.name, ops, trial)
                if cost["admission_bytes"] <= budget:
                    s, mem = trial, cost
                    break
        return s, dict(schedule=asdict(s), budget_bytes=budget, **mem)
    raise MemoryError(
        f"no admitted schedule: smallest estimate {mem['admission_bytes']} bytes, "
        f"budget {budget} bytes, grid {mem['grid_bytes']} bytes"
    )
