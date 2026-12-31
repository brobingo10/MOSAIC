"""Shape and liveness estimates for the full-list CUDA paths.

The explicit array counts are in bytes. Autograd and BLAS workspaces are
backend-dependent estimates, never an allocator guarantee. The user-facing
budget excludes allocations already live at the start of a build.
"""

from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

from mosaic._accelerate.eligibility import PROGRAMS, Program

MIB = 1 << 20


@dataclass(frozen=True)
class Schedule:
    tile: int
    angular_rows: int
    edge_slab: int
    return_bytes: int


def declined(info, reason, *, method):
    """Record why a priced plan retained full lists, without changing admission."""
    if "budget_bytes" in info:
        info["optimization_reason"] = str(reason)
        info.setdefault("optimization_declines", []).append(
            {"method": method, "reason": str(reason)}
        )


def host_fits(info, extra):
    """Charge optional indices in addition to dense host output and validation."""
    limit = info.get("host_limit_bytes")
    return limit is None or info["host_table_bytes"] + extra <= limit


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
        z = op.post.irreps_out.dim
        d = op.up.irreps_in.dim if k > 1 else 0
        dnext = ops[k].up.irreps_in.dim if k < p.depth else 0
        tape += e * (24 * (ang.fout + d) + 8 * ang.nw)
        # A fixed modality needs one-hot primal concatenations and zero
        # tangent suffixes. Keep the original unpadded arrays live as well.
        endpoint = getattr(op, "endpoint", None)
        up = op.up.irreps_in.dim if getattr(endpoint, "up_tail", 0) else 0
        down = op.post.irreps_in.dim if getattr(endpoint, "down_tail", 0) else 0
        tape += 8 * (e * up + n * down)
        # FixedSkip forms and scales a per-site matrix for each scalar path.
        if k > 1 and getattr(endpoint, "embed", None) is None:
            tape += 16 * n * getattr(op, "skip_width", 0)
        dims.append((ang, z, d, dnext, up, down))
    extra = overlap = links = peak = 0
    for k, (a, z, d, dnext, up, down) in enumerate(dims, 1):
        w = max(p.counts[k])
        v = max(p.counts[k - 1]) if k > 1 else 0
        u = n * w
        count = int(np.asarray(p.counts[k - 1])[p.src].sum()) if k > 1 else 0
        links = max(links, 12 * count + 4 * (u + 1) + 16 * (e + u))
        # At most one sender lift and one raw angular tile. Fixed first
        # layer uses the entire first shell, with no sender input or probes.
        raw = 24 * (u if k == 1 else min(u, s.angular_rows)) * a.fout
        x = 24 * n * v * (d + a.fin + up)
        if down:
            rows = u if k == 1 or u <= s.angular_rows else max(s.angular_rows, e)
            raw += 24 * rows * (a.fout + down)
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
    program = PROGRAMS[kind]
    if program is Program.ACE:
        joint, lift, history, scratch, links = _tace(p, s)
    elif program is Program.DENSITY:
        joint, lift, history, scratch, links = ops.density.estimate(p, s)
    elif program is Program.ANGULAR:
        joint, lift, history, scratch, links = _affine(p, ops, s)
    else:
        raise ValueError("unknown CUDA workspace model")
    grid = 72 * p.length
    output = (
        grid * 4
        if grid <= min(s.return_bytes, 2 * MIB)
        else min(grid, max(s.return_bytes, 72 * p.n**2)) + 12 * p.size
    )
    phases = {"geometry": joint, "transport": grid + lift, "finalize": grid + output}
    high = max(phases.values())
    # On a fresh CUDA stream two allocations (17,659,904 bytes in total
    # on the qualified runtime) survived the first angular build. Reserve
    # them independently of tile size, even on an already warm stream.
    cold = 20 * MIB if program is Program.ANGULAR else 0
    return {
        **({"density_work": asdict(ops.density)} if program is Program.DENSITY else {}),
        **({"cold_workspace_bytes": cold} if cold else {}),
        "grid_bytes": grid,
        "host_table_bytes": host_table_bytes(p),
        "history_bytes": history,
        "tile_bytes": scratch,
        "route_bytes": links,
        "phase_estimates": phases,
        "estimate_bytes": high,
        "admission_bytes": int(high * 1.20) + 8 * MIB + cold,
    }


def options(p, b, ops):
    """Successively smaller schedules, including the minimum useful allocation."""
    n = p.n
    if max(p.counts[-1]) > 2**30 or n > 65535:
        raise MemoryError("image dimensions exceed kernel range")
    program = PROGRAMS[b.name]
    tile = min(b.tile, 256 if program is Program.DENSITY else 128, max(p.counts[-1]))
    is_affine = program is Program.ANGULAR
    if is_affine:
        tile = min(tile, max(1, 4096 // n))
    cap = 64 * MIB
    width = max((op.angular.fout for op in ops[1:]), default=1) if is_affine else 1
    rows = min(max(p.counts[-1]) * n, max(1, cap // (24 * width))) if is_affine else tile
    slab = min(128, len(p.src)) if program is Program.ACE else len(p.src)
    s = Schedule(tile, rows, slab, 32 * MIB)
    while True:
        yield s, estimate(p, b.name, ops, s)
        smaller = Schedule(
            max(1, s.tile // 2),
            max(1, s.angular_rows // 2),
            max(1, s.edge_slab // 2) if program is Program.ACE else s.edge_slab,
            max(MIB, s.return_bytes // 2),
        )
        if smaller == s:
            return
        s = smaller


def select(p, b, ops, budget):
    """Prefer full tiles. Recover unrelated phase widths after any reduction."""
    program = PROGRAMS[b.name]
    previous = []
    for s, mem in options(p, b, ops):
        if mem["admission_bytes"] > budget:
            previous.append(s)
            continue
        # Changing geometry slab size need not force one-row Gram tiles.
        # Each candidate must still pass the complete live-byte test.
        knobs = ["tile", "return_bytes"]
        if program is Program.ACE:
            knobs.append("edge_slab")
        if program is Program.ANGULAR:
            knobs.append("angular_rows")
        for key in knobs:
            seen = set()
            for large in previous:
                value = getattr(large, key)
                if value in seen or value <= getattr(s, key):
                    continue
                seen.add(value)
                trial = replace(s, **{key: value})
                if key == "tile" and program in (Program.ACE, Program.DENSITY):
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
