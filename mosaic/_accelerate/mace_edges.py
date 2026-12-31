"""Two density interactions with one native angular/radial derivative graph.

The geometry is common to both layers. Only the cotangents of its narrow
outputs are independent leaves. The sender variation remains a separate
argument of the second tensor product.
"""

from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from math import isfinite

import numpy as np
import torch

from mosaic import _omat
from mosaic._tace.angular import channel_back

from . import Unsupported
from .angular import path_layout
from .joint import geometry_gradient

_EDGE_TILE = 4096  # per call to mace_split in _kernels.c
_EDGE_BYTES = 64 << 20
# Per sender image, channel extraction and its contiguous transpose
# can coexist. Both share the earlier split's 64 MiB tile allowance.
_SENDER_ROWS = min(65536, (64 << 20) // (2 * 24 * 512))


@dataclass(frozen=True)
class Layout:
    """Magnetic intervals in native weight order, one per uvu path."""

    inputs: int
    outputs: int
    channels: int
    paths: tuple
    angular: int = 0

    @property
    def compiled(self):
        """mace_split and mace_links require contiguous output intervals."""
        return (
            self.channels == 128
            and 1 <= self.inputs <= 4
            and 1 <= self.outputs <= 64
            and 1 <= len(self.paths) <= 32
            and self.paths[0][2] == 0
            and self.paths[-1][3] == self.outputs
            and all(1 <= b - a <= 9 for _, _, a, b in self.paths)
            and all(x[3] == y[2] for x, y in zip(self.paths[:-1], self.paths[1:], strict=True))
        )

    @property
    def probe_bytes(self):
        """Angular and sender bases, weight rows, paths and channel packing."""
        c, u, v, w = self.channels, self.inputs, self.outputs, self.angular
        groups = (u + c - 1) // c
        # Include the unsimplified outer product of the input irreps
        # with the angular basis and an equally wide intermediate.
        features = 3 * u + 4 * v + len(self.paths) + 2 * u * w
        return 8 * (w * w + w * groups * (w + c * features))

    @property
    def path_bytes(self):
        """Per bond, beyond J, B and the radial derivatives of both layers."""
        # A, angular tangents, a value/derivative projection and its
        # products with the cotangent. Distinct paths run sequentially.
        path = max(4 * (b - a) + 8 * (d - c) for a, b, c, d in self.paths)
        return 8 * (
            4 * (self.angular + self.inputs * self.outputs) + self.channels * (path + 3) + 36
        )


def layout(tp):
    # path_layout proves a disjoint cover in output order. We read radial
    # weights in instruction order and write to the actual output interval.
    paths = sorted(path_layout(tp), key=lambda p: p.weight.start)
    c = paths[0].channels
    u, v = (
        tuple(accumulate((ir.dim for _, ir in irreps), initial=0))
        for irreps in (tp.irreps_in1, tp.irreps_out)
    )
    if (
        any(m != c for m, _ in tp.irreps_in1)
        or any(m != 1 for m, _ in tp.irreps_in2)
        or any(not isfinite(float(ins.path_weight)) for ins in tp.instructions)
        or any(p.channels != c or p.weight.start != i * c for i, p in enumerate(paths))
        or {p.source for p in paths} != set(range(len(u) - 1))
    ):
        raise Unsupported("unsupported density tensor product layout")
    bounds = tuple((u[p.source], u[p.source + 1], v[p.target], v[p.target + 1]) for p in paths)
    return Layout(u[-1], v[-1], c, bounds, sum(ir.dim for _, ir in tp.irreps_in2))


@torch.no_grad()
def _probe(tp, plan, angular):
    """Measure the linear angular coefficients, including path normalization.

    Each independent multiplicity channel probes one sender component.
    The same operator then acts on the value and all three derivatives.
    """
    c, u, v = plan.channels, plan.inputs, plan.outputs
    width = tp.irreps_in2.dim
    basis = torch.eye(width, dtype=angular.dtype, device=angular.device)
    # Reuse the same independent channels for successive groups of
    # sender components. Discard only zero probes in the last group.
    groups = (u + c - 1) // c
    unit = torch.eye(groups * c, u, dtype=angular.dtype, device=angular.device)
    sender = channel_back(unit.view(groups, c, u), tp.irreps_in1)
    if groups == 1:
        sender = sender.expand(width, -1)
    else:
        sender = sender.repeat(width, 1)
        basis = basis.repeat_interleave(groups, 0)
    raw = tp(sender, basis, basis.new_ones(len(basis), tp.weight_numel))
    maps = _omat.channels(raw, tp.irreps_out, c).reshape(width, groups * c, v)
    return maps[:, :u].reshape(width, u * v)


@torch.no_grad()
def coefficients(tp, plan, angular, da, *, probe=None):
    """Use one measured operator across all tiles of the same interaction."""
    width, u, v = tp.irreps_in2.dim, plan.inputs, plan.outputs
    if angular.shape != (len(da), width) or da.shape[1:] != (3, width):
        raise ValueError("inconsistent MACE angular coordinates")
    maps = _probe(tp, plan, angular) if probe is None else probe
    # On the streamed CPU path the output replaces the full bond tape.
    # Bound the temporary concatenation even for very long edge lists.
    step = max(1, _EDGE_BYTES // (32 * width))
    if not da.is_cuda and len(da) > step:
        out = da.new_empty(len(da), 4, u * v)
        for lo in range(0, len(da), step):
            tile = slice(lo, lo + step)
            torch.matmul(torch.cat((angular[tile, None], da[tile]), 1), maps, out=out[tile])
        return out.view(len(da), 4, u, v)
    variations = torch.cat((angular[:, None], da), 1)
    return (variations @ maps).reshape(len(da), 4, u, v)


@torch.no_grad()
def contract(plan, x, g, w, dw, maps, *, mixed):
    """Per path, form the message J, mixed sender B, and ordered A-W term L."""
    e, c = len(x), plan.channels
    J = x.new_empty(e, 3, g.size(1))
    B = x.new_zeros(e, 3, x.size(1)) if mixed else None
    L = x.new_zeros(e, 3, 3)
    for p, (u0, u1, v0, v1) in enumerate(plan.paths):
        d, q = u1 - u0, v1 - v0
        src, dst = slice(c * u0, c * u1), slice(c * v0, c * v1)
        A = maps[:, :, u0:u1, v0:v1]
        X = x[:, src].reshape(e, c, d)
        G = g[:, dst].reshape(e, c, q)
        R = w[:, p * c : (p + 1) * c, None]
        dr = dw[:, :, p * c : (p + 1) * c, None]
        # (X A) W' and (X A') W. Contract channels after both terms.
        XA = X[:, None] @ A
        out = J[:, :, dst].view(e, 3, c, q)
        out.copy_(XA[:, 1:] * R[:, None])
        out.addcmul_(XA[:, :1], dr)
        if mixed:
            GA = G[:, None] @ A.mT
            grad = B[:, :, src].view(e, 3, c, d)
            grad.addcmul_(GA[:, 1:], R[:, None])
            grad.addcmul_(GA[:, :1], dr)
            del GA
        L.baddbmm_((XA[:, 1:] * G[:, None]).sum(-1), dr.squeeze(-1).mT)
        del XA
    return J, B, L


def _channels(lr, plan, rows):
    x = _omat.channels(rows, lr.layer.conv_tp.irreps_in1, plan.channels)
    return x.transpose(-2, -1).contiguous().view(-1, 3, plan.inputs, plan.channels)


def _pool(plan, lr, p, previous):
    """Pack each sender once, retaining every physical slot in its own frame."""
    lr.sender_table = _channels(lr, plan, torch.cat(previous)), p.cuts[1][p.src]


def links(plan, kernel, lr, edge, mapped, rows, msg):
    """Apply the unweighted value map to every actual incoming tangent."""
    from . import cpu

    if hasattr(lr, "sender_table"):
        x, first = lr.sender_table
        offsets = first[edge.numpy()]
    else:
        # The mixed derivative already padded these rows per edge.
        x = _channels(lr, plan, rows)
        offsets = np.arange(len(edge)) * (rows.size(1) // 3)
    counts = np.fromiter(map(len, mapped), dtype=np.int64)
    which = np.repeat(np.arange(len(edge)), counts)
    targets = np.concatenate(mapped)
    rank = np.arange(len(which)) - (counts.cumsum() - counts)[which]
    source = offsets[which] + rank
    triples = np.column_stack((which, source, targets))
    index = torch.from_numpy(triples[np.argsort(targets, kind="stable")])
    cpu.links(plan, x, kernel[edge], lr.weights[edge], index, msg)


def _sender_batch(mapped):
    # A padded packet has at most one link per sender image, so bounding
    # source rows also enforces the larger C limit on incoming addresses.
    return min(_EDGE_TILE, _SENDER_ROWS // max(map(len, mapped)))


def _edge_batch(plan):
    # Allow the tiled J/B outputs, a contiguous sender and adjoint
    # gather, the probe and the largest active path to coexist.
    # Receiver-local C calls gather four radial rows and four angular
    # maps per bond. Eager torch contractions use the path temporaries.
    packet = 32 * (plan.channels * len(plan.paths) + plan.inputs * plan.outputs) + 288
    edge = 32 * plan.channels * (plan.inputs + plan.outputs) + max(packet, plan.path_bytes)
    return min(_EDGE_TILE, (_EDGE_BYTES - plan.probe_bytes) // edge)


class ReceiverBonds:
    """Evaluate J once at its receiver, retaining the much narrower mixed term."""

    def __init__(self, lr, plan, x, adjoint, da, dw):
        self.plan, self.x, self.adjoint, self.dw = plan, x, adjoint, dw
        self.maps = coefficients(lr.layer.conv_tp, plan, lr.angular, da)
        self.width = plan.channels * plan.outputs
        self.visited = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        if lr.k:
            lr.B = x.new_empty(len(x), 3, plan.channels * plan.inputs)

    def deposit(self, jet, lr, index, col, msg):
        from . import cpu

        step = _edge_batch(self.plan)
        for lo in range(0, len(index), step):
            sl = slice(lo, lo + step)
            ids = index[sl]
            j, b, h = cpu.split(
                self.plan,
                self.x[ids],
                self.adjoint[jet.dst[ids]],
                lr.weights[ids],
                self.dw[ids],
                self.maps[ids],
                mixed=bool(lr.k),
            )
            msg[col[sl]] = j
            if lr.k:
                lr.B[ids] = b
            # K already contains the narrow second derivatives and the
            # pair potential. Both angular/radial orders are still needed.
            jet.K[ids] += h + h.mT
            self.visited[ids] = True
            del j, b, h


@dataclass(frozen=True)
class Split:
    plans: tuple
    contraction: object = contract
    transport: object = None
    factor: object = _omat.Factored
    pooled: bool = False
    stream: bool = False
    grouped_links: bool = False

    def _sender(self, lr, plan, kernel):
        if self.grouped_links:
            lr.link_map = plan, kernel
            return
        lr.sender_transport = partial(self.transport, plan, kernel)
        lr.sender_batch = _sender_batch
        if self.pooled:
            lr.sender_setup = partial(_pool, plan)

    def _bond(self, lr, dst, g, plan, da, dw, x):
        # Only J, B and the optional sender kernel survive a tile. CUDA
        # uses tensor contractions and has no C edge-count restriction.
        n = len(dst)
        step = n if da.is_cuda else min(n, _edge_batch(plan))
        active = lr.k and self.transport is not None
        probe = None
        if step < n:
            probe = _probe(lr.layer.conv_tp, plan, lr.angular)
            c = plan.channels
            lr.J = da.new_empty(n, 3, c * plan.outputs)
            lr.B = da.new_empty(n, 3, c * plan.inputs) if lr.k else None
            L = da.new_empty(n, 3, 3)
            if active:
                kernel = da.new_empty(n, plan.inputs, plan.outputs)
        for lo in range(0, n, step):
            sl = slice(lo, lo + step)
            A = coefficients(lr.layer.conv_tp, plan, lr.angular[sl], da[sl], probe=probe)
            j, b, h = self.contraction(
                plan,
                x[sl].contiguous(),
                g[dst[sl]],
                lr.weights[sl].contiguous(),
                dw[sl],
                A,
                mixed=bool(lr.k),
            )
            if step == n:
                lr.J, lr.B, L = j, b, h
                if active:
                    kernel = A[:, 0].contiguous()
            else:
                lr.J[sl], L[sl] = j, h
                if lr.k:
                    lr.B[sl] = b
                if active:
                    kernel[sl] = A[:, 0]
            del j, b, h, A
        if active:
            self._sender(lr, plan, kernel)
        return L

    def __call__(self, layers, grads, dst, angular):
        # Autograd accumulated the two angular cotangents in the original
        # periodic energy reverse, including the second layer's sender path.
        left, right = layers
        if left.r is not right.r or right.pair is not None:
            raise ValueError("expected shared two-layer MACE geometry")
        targets = (angular, left.weights, left.rho, right.weights, right.rho)
        leaves = tuple(
            a.detach().requires_grad_()
            for a in (
                grads[angular],
                grads[left.weights],
                grads[left.d][dst],
                grads[right.weights],
                grads[right.d][dst],
            )
        )
        # Share the local gradient and row probes with affine messages, but
        # check the native periodic adjoint before taking second derivatives.
        constant = () if left.pair is None else ((left.pair, grads[left.pair]),)
        dr = geometry_gradient(left.r, targets, leaves, constant=constant, strict=True)
        _omat.check(dr, grads[left.r])
        derivative = _omat.ordinary if dr.is_cuda else _omat.grouped_grad
        da, du, left.D, dv, right.D, K = derivative(dr, (*leaves, left.r))
        # The two polynomial half-Hessians are no longer needed once
        # contracted with their adjoints. Retire both before allocating J.
        inputs = [(lr.x.detach(), grads[lr.total]) for lr in layers]
        for lr in layers:
            lr.weights = lr.weights.detach()
            _omat.local_hessian(lr, grads, compact=not dr.is_cuda)
        for lr, dw, plan, (x, g) in zip(layers, (du, dv), self.plans, inputs, strict=True):
            if self.stream:
                lr.bonds = ReceiverBonds(lr, plan, x, g, da, dw)
                if lr.k:
                    self._sender(lr, plan, lr.bonds.maps[:, 0])
                continue
            L = self._bond(lr, dst, g, plan, da, dw, x)
            # The narrow graph sees A'' and W'', but neither mixed order.
            K = K + L + L.mT
        _omat.check(K, K.mT)
        return K


def layouts(net, p):
    """Require shared angular data and independent weighted uvu paths."""
    layers = net.model.interactions
    plans = tuple(layout(layer.conv_tp) for layer in layers)
    if (
        p.depth != 2
        or not len(p.src)
        or len(plans) != 2
        or not 0 < plans[0].angular == plans[1].angular
    ):
        raise Unsupported("unqualified split layout")
    return plans


def prepare(net, p):
    if net.device.type != "cpu":
        raise Unsupported("expected a CPU split tape")
    plans = layouts(net, p)
    if any(_edge_batch(s) < 1 for s in plans):
        raise Unsupported("one split edge would exceed the CPU tile budget")
    return Split(plans)


def _links(p):
    # Incoming edges can be split, but even one sender and the complete
    # target message must fit the ABI.
    return max(p.counts[1]) <= _SENDER_ROWS and max(p.counts[2]) <= 2048


def _reuse(p):
    """Estimate channel packing traffic, including the C input scans."""
    total = p.total[1]
    # Concatenation, extraction and contiguous transpose may coexist.
    if 3 * total > 2 * _SENDER_ROWS:
        return False
    batch = min(_EDGE_TILE, _SENDER_ROWS // max(p.counts[1]))
    calls = sum((len(e) + batch - 1) // batch for e in p.edges)
    links = sum(p.counts[1][i] for i in p.src)
    # Per incidence, two read/write pairs and a validation scan.
    # Pool once (three pairs), then scan all sources for each call.
    return 5 * links > 2 * (6 + calls) * total


def _stream(p, plans):
    """Amortize two extra CPU dispatches per site by avoiding a wide tape."""
    width = sum(t.channels * t.outputs for t in plans)
    wide = 24 * len(p.src) * (width + plans[1].channels * plans[1].inputs)
    return wide > max(64 << 20, p.n << 20)


def _work(net, p, plans):
    """Additional geometry leaves plus the returned grid and image history."""
    # Contributions shared with ordinary OMAT, e.g. the full product
    # polynomial tape, are not additional scratch for this optimization.
    first, last = net.model.interactions
    angular = first.conv_tp.irreps_in2.dim
    weights = sum(s.channels * len(s.paths) for s in plans)
    leaves = 24 * (angular + weights + 2) * len(p.src)
    history = 24 * (last.linear_up.irreps_out.dim + last.skip_tp.irreps_out.dim) * p.total[1]
    return 3 * 72 * p.length + history + leaves + _EDGE_BYTES


def _incoming(p, plans, available):
    """Price retained sender coefficients separately from the bond tile."""
    if not _links(p):
        return None, False, False, 0
    last = plans[-1]
    e = len(p.src)
    kernel = 8 * e * last.inputs * last.outputs
    if kernel > available:
        return None, False, False, 0
    # In the receiver-local variant, the sender kernel is a view into
    # the full four angular rows. Keep the inputs and adjoints as well.
    tape = 8 * sum(
        e * (4 * t.inputs * t.outputs + t.channels * t.inputs) + p.n * t.channels * t.outputs
        for t in plans
    )
    stream = tape <= available and _stream(p, plans)
    keep = tape if stream else kernel
    table = 24 * last.channels * last.inputs * p.total[1]
    pooled = table + keep <= available and _reuse(p)
    return links, pooled, stream, keep + (table if pooled else 0)


def _group(p, numbers, batch):
    """Does composing the elemental maps pay for the occupied panels?"""
    kinds = len(set(numbers))
    sizes = Counter(zip(p.counts[1], numbers, strict=True))
    rows = sum(w * (count - count % batch) for (w, _), count in sizes.items())
    # Four 128^3 compositions per species, versus one 128^2 map saved
    # for each direction and each of the 16 magnetic components. Leave
    # 50% headroom for grouping, small buckets and index operations.
    setup = 4 * kinds * 128
    saved = 3 * 16 * rows
    return 2 * saved >= 3 * setup and 2 * rows >= p.total[1]


def _batches(model, p, numbers, plans, available, *, grouped_links):
    """Qualify composition by occupied groups, then price the actual team width."""
    from .mace_projection import Batch, compose

    # Elemental projection can be composed only on a nonresidual first step.
    if not _omat.projected_first(model) or not _group(p, numbers, 4):
        return None, 0
    w, v = (int(max(p.counts[k])) for k in (1, 2))
    # Four common channel maps, then both the element and its composed
    # projection for each species, coexist with a group of site tangents.
    maps = 8 * 4 * 128**2 * (2 * len(set(numbers)) + 1)
    size = min(16, max(4, torch.get_num_threads()))
    size = min(size, (min(available, 32 << 20) - maps) // (24 * w * 12288))
    if size < 4:
        return None, 0
    try:
        first = compose(model.interactions[0], size)
    except Unsupported:
        return None, 0
    scratch = maps + 24 * size * w * 12288
    # The second layer cannot compose element maps. Its grouped transport
    # owns all sender rows, a packet of direct and mixed gathers, and one
    # destination array shared by equally wide receivers. Streamed bonds
    # use individual receivers instead, preserving the per-edge visit check.
    last = plans[1]
    rows = size * p.degree * w
    second = model.interactions[1]
    if (
        grouped_links
        and last.inputs == 4
        and last.outputs <= 40
        and second.linear.irreps_out.dim == 2048
        and model.products[1].linear.irreps_out.dim == 128
        and p.total[1] <= _SENDER_ROWS
        and size * v <= 2048
        and size * p.degree <= _EDGE_TILE
        and rows <= 1048576
    ):
        table = 3 * 24 * 512 * int(p.total[1])
        factors = 24 * size * v * (5120 + 6 * 2048) + (1 << 20) * size
        mixed = rows * (2 * 24 * 512 + 512) + 24 * size * (v + p.degree) * 5120
        charge = table + max(factors, mixed)
        if charge <= min(available, 128 << 20):
            return (first, Batch(size)), max(scratch, charge)
    return (first, None), scratch


def select(net, p, numbers):
    """Plan the two independent optimizations before differentiating."""
    from . import cpu
    from .mace_joint import Polynomial

    if net.product_layout == "portable" or p.depth != 2:
        raise Unsupported("retain the native polynomial kernel")
    plan = prepare(net, p)
    charge = _work(net, p, plan.plans)
    if charge > 512 << 20:
        raise Unsupported("split workspace estimate")
    if not all(s.compiled for s in plan.plans) or cpu.library() is None:
        return plan, None, {"edge_derivatives": "torch", "split_workspace_bytes": charge}

    transport, pooled, stream, extra = _incoming(p, plan.plans, (512 << 20) - charge)
    factor = Polynomial if Polynomial.supports(net.model) else _omat.Factored
    batches, scratch = _batches(
        net.model,
        p,
        numbers,
        plan.plans,
        (512 << 20) - charge - extra,
        grouped_links=transport is not None and not stream and not pooled,
    )
    both = batches is not None and batches[1] is not None
    plan = Split(
        plan.plans,
        contraction=cpu.split,
        transport=transport,
        factor=factor,
        pooled=pooled,
        stream=stream,
        grouped_links=both,
    )
    details = {"edge_derivatives": "cpu", "split_workspace_bytes": charge + extra + scratch}
    if transport is not None:
        details["site_transport"] = "incoming-links"
        if pooled:
            details["sender_table_rows"] = p.total[1]
        if stream:
            details["bond_packet_edges"] = [min(p.degree, _edge_batch(t)) for t in plan.plans]
    if factor is not _omat.Factored:
        details.update(site_polynomial="monomials", reduced_polynomial=True)
    if batches:
        details.update(
            site_batch=batches[0].size, site_layers=[1, 2] if both else [1], site_variant="composed"
        )
    return plan, batches, details
