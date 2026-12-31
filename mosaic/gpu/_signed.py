"""Full image tables from signed density-MACE representatives on CUDA.

The exact lattice and slot permutations are host planning data. Keep all
three Cartesian directions per representative, use the release's transport
and mixed kernels with reduced link tables, and expand the right factor
before GEMM. The group acts once on the accumulated signed image grid.
Use CUDA tensor operations for verification, expansion and averaging so
that the automatic route needs no additional runtime compilation.
"""

import math
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from types import SimpleNamespace

import numpy as np
import torch

from mosaic import _omat
from mosaic._accelerate import Unsupported, certify, mace_symmetry
from mosaic._accelerate.images import encoded
from mosaic._accelerate.mace_joint import Joint
from mosaic._accelerate.symmetry import Group

from ._images import Grid, Images, Links
from ._runtime import Unavailable, module, tensors

_BLOCKS = 512 * 1024


def choose(b, crystal, p, budget, info):
    """Inspect signs only where enough CUDA work can be eliminated."""
    if p.n != 5 or p.depth != 2 or len(p.src) < 220 or p.total[2] < 1350:
        return None
    try:
        return prepare(b, crystal, p, budget, info, mace_symmetry.SIGNED, automatic=True)
    except (Unsupported, Unavailable):
        # This is preflight. The ordinary GPU OMAT program is still valid.
        return None


def characters():
    signs = np.concatenate(
        [
            np.array(
                [certify.monomial(l, q)[1] for q in certify.D2[1:3]]
                + [np.full(2 * l + 1, (-1) ** l)]
            )
            for l in range(4)
        ],
        axis=1,
    )
    return np.array([1, 2, 4], dtype=np.int32) @ (signs < 0)


@lru_cache(maxsize=32)
def _forbidden(shape):
    """Magnetic dimensions only. This host mask contains no model data."""
    codes = characters()
    # Two proper rotations and inversion generate all signs.
    # XOR combines the three characters, with zero the trivial action.
    char = np.zeros((), dtype=np.int32)
    for width in shape:
        if width not in (1, 3, 5, 7, 16):
            raise Unsupported("unrecognized angular channel")
        l = 0 if width == 16 else width // 2
        char = char[..., None] ^ codes[l * l : l * l + width]
    return char.reshape(-1, 1) != 0


def verify(model, expected):
    """Check each stored value on CUDA, including subnormal entries."""
    checks = list(mace_symmetry.inspected(certify.coupling_buffers(model), expected))
    dev = torch.device("cuda", torch.cuda.current_device())
    flags = []
    for _, data, orders in checks:
        if len(orders) > 4 or any(
            o != [0, 1, 2, 3] and (len(o) != 1 or o[0] not in range(4)) for o in orders
        ):
            raise Unsupported("unsupported magnetic index")
        if data.dtype != torch.float64 or data.device != dev:
            raise Unsupported("expected FP64 signed CUDA constants")
        mask = torch.as_tensor(_forbidden(tuple(data.shape[: len(orders)])), device=dev)
        raw = data.reshape(len(mask), -1)
        nz = raw != 0
        flags.extend((nz.any(), torch.isfinite(raw).all(), ~(nz & mask).any()))
    passed = torch.stack(flags).view(len(checks), 3).all(dim=1)
    for (name, _, _), ok in zip(checks, passed.tolist(), strict=True):
        if not ok:
            raise Unsupported(f"signed action forbidden by {name}")


@lru_cache(maxsize=2)
def rules(outputs):
    """Fixed host offsets only, independent of model parameters and geometry."""
    law = characters()
    if outputs not in (1, 3):
        raise Unsupported("expected a scalar or vector polynomial")
    entries = []
    for o in range(outputs):
        for degree in range(1, 4):
            for indices in combinations_with_replacement(range(16), degree):
                sign = law[(outputs // 2) ** 2 + o]
                for i in indices:
                    sign ^= law[i]
                # The device certificate established these entries are all zero.
                if sign:
                    continue
                offsets = []
                for perm in sorted(set(permutations(indices))):
                    r = o
                    for index in perm:
                        r = 16 * r + index
                    offsets.append(r)
                entries.append(
                    (o, *indices, *([-1] * (3 - degree)), *offsets, *([-1] * (6 - len(offsets))))
                )
    return torch.tensor(entries, dtype=torch.int, device="cpu")


class Polynomial:
    def __init__(self, op):
        self.u = tuple(op.U_tensors(d).detach().contiguous() for d in (1, 2, 3))
        self.w = tuple(
            w.detach().contiguous() for w in (*reversed(_omat._weights(op)), op.weights_max)
        )
        self.outputs = self.u[0].numel() // (16 * self.u[0].size(-1))
        self.rows = rules(self.outputs)

    @torch.no_grad()
    def coefficients(self, x, attrs):
        n = len(x)
        out = self.outputs
        for d, (u, w) in enumerate(zip(self.u, self.w, strict=True), 1):
            if (
                not 1 <= u.size(-1) <= 128
                or u.numel() != out * 16**d * u.size(-1)
                or w.shape != (attrs.size(1), u.size(-1), 128)
            ):
                raise ValueError("invalid signed CUDA weights")
        if x.shape != (n, 128, 16) or attrs.shape[0] != n or not 1 <= n <= 5:
            raise ValueError("invalid signed CUDA input")
        dev = x.device
        ids = _omat.species_indices(attrs)
        values = x.detach().transpose(1, 2).contiguous()
        offsets = self.rows.to(device=dev)
        value = x.new_zeros(n, out, 128)
        jac = x.new_zeros(n, out, 16, 128)
        half = x.new_zeros(n, out, 16, 16, 128)
        tensors(
            dev,
            (torch.float64, (values, *self.u, *self.w, value, jac, half)),
            (torch.long, (ids,)),
            (torch.int, (offsets,)),
        )
        module("polynomial.cu").launch(
            "reduce_monomials",
            (len(offsets), n, 1),
            (128, 1, 1),
            values,
            ids,
            offsets,
            *self.u,
            *self.w,
            value,
            jac,
            half,
            *(u.size(-1) for u in self.u),
            out,
        )
        return (
            value.transpose(1, 2).reshape(n * 128, out, 1),
            jac.permute(0, 3, 1, 2).reshape(n * 128, out, 16),
            half.permute(0, 4, 1, 2, 3).reshape(n * 128, out * 16, 16),
        )


class SignedGroup(Group):
    def edge_permutations(self, p):
        """Use the support's injective integer labels inside its checked box."""
        key = p.first * p.n + p.dst
        order = np.argsort(key)
        if len(np.unique(key)) != len(key):
            raise Unsupported("parallel identical bonds")
        r = -p.S @ self.W + self.b[:, p.src] - self.b[:, p.dst]
        query = encoded(p, self.pi[:, p.src], r) * p.n + self.pi[:, p.dst]
        if not np.all(np.sort(query, axis=1) == key[order]):
            raise Unsupported("graph not preserved")
        return order[np.searchsorted(key[order], query)]


def prepare(b, crystal, p, budget, info, method, *, automatic=False):
    if (
        b.device.type != "cuda"
        or b.product_layout == "portable"
        or p.N > 1000000
        or not mace_symmetry.prefer(p)
        or method not in (mace_symmetry.SIGNED, mace_symmetry.REDUCE)
    ):
        raise Unsupported("outside signed CUDA layout")
    # Includes the second grid (<= 500,000 blocks), bounded gather and
    # integer action arrays as well as representative maps and signs.
    extra = 192 << 20
    if budget < info["admission_bytes"] + extra:
        raise Unsupported("signed CUDA workspace")
    group = SignedGroup(crystal, "signs")
    if group.order not in (4, 8) or min(map(len, group.stabilizer.values())) < 2:
        raise Unsupported("no qualifying signed receiver symmetry")
    layout = mace_symmetry.Layout(crystal, p, group, directions=False)
    if automatic and (
        group.order != 8 or len(group.rep) != p.n or 3 * len(layout.rep) > len(p.src)
    ):
        raise Unsupported("insufficient signed CUDA reuse")
    layout.plan = mace_symmetry.covariance(b.model, verify=verify)
    if method == mace_symmetry.REDUCE:
        module("polynomial.cu")
        for product in b.model.products:
            for op in product.symmetric_contractions.contractions.children():
                if any(not 1 <= op.U_tensors(d).size(-1) <= 128 for d in (1, 2, 3)):
                    raise Unsupported("signed CUDA polynomial width")
    layout.bind(b.model)
    route = Plan(p, layout, b.device, method)
    info.update(
        symmetry_method=method,
        signed_transform="cuda-gather",
        group=group.order,
        orbit_sites=len(group.rep),
        orbit_edges=len(layout.rep),
        signed_workspace_bytes=extra,
        admission_bytes=info["admission_bytes"] + extra,
    )
    return route


class Plan:
    def __init__(self, p, layout, device, method):
        self.layout = s = layout
        self.method = method
        self.device = dev = torch.device("cuda", torch.cuda.current_device())
        if device.index not in (None, dev.index):
            raise Unavailable("select the restored device")
        g = s.g
        self.dims = tuple(map(int, p.out_dims))
        self.n = p.n
        action = np.column_stack((g.pi, g.b.reshape(g.order, -1), g.W.reshape(g.order, -1)))
        if (
            action.shape != (g.order, 4 * p.n + 9)
            or action.dtype.kind != "i"
            or action.max() > 10**7
            or action.min() < -(10**7)
            or not np.all(np.sort(g.pi, axis=1) == np.arange(p.n))
            or len(self.dims) != 3
            or any(v < 1 or v % 2 == 0 for v in self.dims)
            or int(np.prod(self.dims)) * p.n**2 != p.length
        ):
            raise Unsupported("invalid signed CUDA image action")
        self.action = self.index(action)
        self.sites = {}
        self.maps(p)
        # Angular action in copy-major (128, 16) order for the site factors.
        law = mace_symmetry._signs(g, [(1, l) for l in range(4)])
        ones = torch.ones(g.order, 128, dtype=torch.float64)
        scalar = ones[:, :1]
        hidden = torch.cat((ones, s.q.repeat(1, 128)), 1)
        base = torch.cat((scalar, law.repeat(1, 128)), 1)
        self.signs = {a.size(1): a.to(dev) for a in (hidden, base, torch.cat((base, ones), 1))}
        for name in (
            "leg",
            "owner",
            "row",
            "col",
            "sites",
            "edges",
            "local",
            "q",
            "angular",
            "cartesian",
            "vector",
        ):
            setattr(s, name, getattr(s, name).to(dev))
        s.primal = [x.to(dev) for x in s.primal]
        s.tangent = [x.to(dev) for x in s.tangent]

    def index(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device, dtype=torch.long)

    def transport(self, slots, ops, count):
        if (
            slots.shape != ops.shape
            or slots.ndim != 1
            or not 1 <= len(slots) <= 65535
            or slots.min() < 0
            or slots.max() >= count
            or ops.min() < 0
            or ops.max() >= self.layout.g.order
        ):
            raise Unsupported("invalid signed slot map")
        return self.index(np.column_stack((slots, ops))), count

    def maps(self, p):
        s = self.layout
        g = s.g
        # Every represented sender receives exactly one Cartesian packet
        # per physical first-layer slot, including its own zero image.
        src = np.full(p.total[1], -1, np.int64)
        op = np.full_like(src, -1)
        incoming, mixed, ends, columns = [], [], [], []
        previous = total = full = edges = 0
        labels = np.concatenate(p.orders[1])
        for i in g.rep:
            for k in (1, 2):
                f = s.frames[k, i]
                left, right = p.pairs(k, i)
                weights = np.bincount(f.owner) * f.multiplicity
                count = len(f.rep)
                self.sites[k, i] = SimpleNamespace(
                    left=self.index(left[f.rep]),
                    right=self.index(right),
                    weight=torch.as_tensor(weights, dtype=torch.float64, device=self.device),
                    expand=self.transport(f.owner, f.transport, count),
                    rows=count,
                    start=total if k == 2 else previous,
                    edge=edges,
                )
            old, f = s.frames[1, i], s.frames[2, i]
            for j in np.unique(g.pi[:, i]):
                h = g.transport[j]
                rows = np.arange(old.size) if h == g.unit else g.mapping(p, 1, i, [h])[0]
                row = p.cuts[1][j] + rows
                src[row] = previous + old.owner
                op[row] = g.table[h, old.transport]
            previous += len(old.rep)
            physical = p.edges[i]
            sizes = np.asarray(p.counts[1])[p.src[physical]]
            which = np.repeat(np.arange(len(physical)), sizes)
            source = (
                p.cuts[1][p.src[physical[which]]]
                + np.arange(len(which))
                - (sizes.cumsum() - sizes)[which]
            )
            # Support.gather(2,i) on the concatenated incoming links. The
            # second-shell labels are unique and include the first shell.
            query = labels[source] - p.rr[physical[which]]
            target = p.orders[2][i]
            lookup = np.full(p.N, len(target), dtype=np.int32)
            lookup[target] = np.arange(len(target))
            dst = lookup[query]
            if dst.max() >= len(target) or not np.array_equal(target[dst], query):
                raise Unsupported("signed incoming image missing from support")
            # Transport into representative slots from *all* physical links.
            loc = np.full(f.size, -1, np.int64)
            loc[f.rep] = total + np.arange(len(f.rep))
            use = loc[dst] >= 0
            incoming.append(np.column_stack((physical[which[use]], source[use], loc[dst[use]])))
            # A mixed derivative is attached to a representative bond, but
            # uses all first-layer slots of that physical sender.
            pick = s.pick[i]
            own = np.full(len(physical), -1, np.int64)
            own[pick] = edges + np.arange(len(pick))
            use = own[which] >= 0
            mixed.append(np.column_stack((own[which[use]], source[use], full + dst[use])))
            ends.append(np.column_stack((left[old.rep[1:]], np.full(len(pick), left[0]))))
            columns.append(right)
            edges += len(pick)
            total += len(f.rep)
            full += f.size
        if edges != len(s.rep):
            raise Unsupported("incomplete MACE signed link coverage")
        self.sender = self.transport(src, op, previous)
        self.links = Links(*np.vstack(incoming).T, (len(p.src), len(src), total), self.device)
        links = Links(*np.vstack(mixed).T, (edges, len(src), full), self.device)
        self.mixed = SimpleNamespace(
            links=links,
            ends=self.index(np.vstack(ends)),
            pairs=(None, self.index(np.concatenate(columns))),
            grid_length=p.length,
            device=self.device,
        )

    def expand(self, values, route):
        slot, count = route
        width = values.size(-1)
        x = values.view(count, 3, width)
        q = self.layout.q
        signs = self.signs[width]
        if signs.shape != (len(q), width) or q.shape != (self.layout.g.order, 3):
            raise ValueError("invalid signed expansion")
        tensors(self.device, (torch.float64, (x, q, signs)), (torch.long, (slot,)))
        op = slot[:, 1]
        out = x.index_select(0, slot[:, 0])
        out.mul_(q.index_select(0, op).unsqueeze(2))
        out.mul_(signs.index_select(0, op).unsqueeze(1))
        return out

    def average(self, grid):
        """Average the action on (i, R, j) in bounded slabs of translations.

        The source is (pi[i], R W + shift[j] - shift[i], pi[j]).
        Summing over the group includes all inverses. A Cartesian sign
        acts as its own inverse on both endpoints of the gathered block.
        """
        n, order = self.n, self.layout.g.order
        q = self.layout.q
        if grid.shape != (n * n * math.prod(self.dims), 9):
            raise ValueError("invalid signed grid")
        tensors(self.device, (torch.float64, (grid, q)), (torch.long, (self.action,)))
        signs = (q[:, :, None] * q[:, None, :]).view(order, 1, 9)
        dev = grid.device
        axes = self.dims
        dims = torch.as_tensor(axes, device=dev)
        volume = len(grid) // (n * n)
        moves = self.action[:, 4 * n :].view(order, 3, 3)
        shifts = self.action[:, n : 4 * n].view(order, n, 3)
        pi = self.action[:, :n]
        # Coordinates in (group, i, R, j) order. Leave the i and j dimensions
        # small until the final integer translation. W can mix lattice axes.
        anchors = shifts[:, None, None, :, :] - shifts[:, :, None, None, :] + dims // 2
        images = pi[:, :, None, None] * (n * volume) + pi[:, None, None, :]
        acc = torch.empty_like(grid)
        bad = torch.zeros((), device=dev, dtype=torch.bool)
        # At most 36 MiB of gathered FP64 blocks, even for a skewed cell.
        tile = max(1, _BLOCKS // (order * n * n))
        for start in range(0, volume, tile):
            rows = slice(start, min(start + tile, volume))
            x = torch.arange(start, rows.stop, device=dev)
            a = (x // (axes[1] * axes[2])) - axes[0] // 2
            b = (x // axes[2]) % axes[1] - axes[1] // 2
            c = x % axes[2] - axes[2] // 2
            delta = sum(t[None, :, None] * moves[:, None, k, :] for k, t in enumerate((a, b, c)))
            r = delta[:, None, :, None, :] + anchors
            invalid = ((r < 0) | (r >= dims)).any(-1)
            raw = grid.view(n, volume, n, 9)[:, rows]
            bad |= (invalid.any(0) & (raw != 0).any(-1)).any()
            # Invalid source rows can only be rectangular padding. Suppress
            # those contributions before reducing and reject any lost support.
            r.masked_fill_(invalid[..., None], 0)
            u, v, w = r.unbind(-1)
            addr = images + ((u * axes[1] + v) * axes[2] + w) * n
            values = grid.index_select(0, addr.flatten()).view(order, -1, 9)
            values.masked_fill_(invalid.view(order, -1, 1), 0.0)
            acc.view(n, volume, n, 9)[:, rows].copy_(values.mul_(signs).sum(dim=0).view_as(raw))
            del r, u, v, w, values
        if bad.item():
            raise ArithmeticError("nonzero outside the signed image box")
        return acc.div_(order)

    @torch.no_grad()
    def images(self, jet, p, op, schedule):
        acc = Grid(p, self.device, return_bytes=schedule.return_bytes)
        acc.edges(jet)
        prev = []
        skip = {}
        for k, lr in enumerate(jet.layers, 1):
            if k == 2:
                full = self.expand(torch.cat(prev), self.sender)
                Images.add_mixed(
                    self.mixed, acc.grid, lr.B * self.layout.edges[:, None, None], full
                )
                bound = op.bind(lr.angular, lr.weights)
            for loc, i in enumerate(self.layout.g.rep):
                f = self.sites[k, i]
                size = self.sites[1, i].rows - 1
                piece = slice(f.edge, f.edge + size)
                msg = lr.J.new_zeros(f.rows, 3, lr.J.size(-1))
                rho = lr.D.new_zeros(f.rows, 3, 1)
                msg[0], rho[0] = lr.center[loc], lr.center_d[loc]
                msg[1 : size + 1], rho[1 : size + 1] = lr.J[piece], lr.D[piece]
                if k == 2:
                    bound.add(full, self.links, msg, first=f.start)
                h, a, b = _omat.site(
                    jet, lr, loc, msg.flatten(0, 1), rho.flatten(0, 1), skip.get(i), None
                )
                if k == 1:
                    nxt = jet.layers[1]
                    prev.append(nxt.layer.linear_up(h))
                    skip[i] = _omat.element(nxt, h, jet.attrs[loc])
                a = (a.view(f.rows, 3, -1) * f.weight[:, None, None]).flatten(0, 1)
                b = self.expand(b, f.expand).flatten(0, 1)
                for start in range(0, f.rows, schedule.tile):
                    end = start + schedule.tile
                    acc.add(f.left[start:end], f.right, a[3 * start : 3 * end] @ b.T)
                del msg, rho, h, a, b
        acc.grid = self.average(acc.grid)
        return acc.finish()

    @property
    def metadata(self):
        return {
            "symmetry_method": self.method,
            "signed_transform": "cuda-gather",
            "group": self.layout.g.order,
            "derivative": "signed representative bond derivatives and full image transport",
            "orbit_edges": len(self.layout.rep),
            "orbit_sites": len(self.layout.g.rep),
            "incoming_links": len(self.links.ids),
        }

    def build(self, b, crystal, q, types):
        factor = Polynomial if self.method == mace_symmetry.REDUCE else _omat.Factored
        jet = Joint(b, crystal, q.support, self.layout, reduce=False, factor=factor)
        r, h = self.images(jet, q.support, q.operations, q.schedule)
        return jet, r, h
