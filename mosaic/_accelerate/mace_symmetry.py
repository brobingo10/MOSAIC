"""Exact signed site and edge actions for the two full-table MACE programs.

The diagonal signs preserve the inspected coupling arrays of OMAT-0.
Qualify the loaded model and signed image permutations again for every build.
"""

import math
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from . import Unsupported, certify, cpu
from .angular import sectors
from .frames import SlotFrame, rotate
from .images import slot_perms
from .mace_edges import Split, layout, layouts
from .symmetry import Group, representatives

SIGNED = "signed-joint-links"
REDUCE = "reduce-poly-signed-joint-links"


def prefer(p):
    """Try certification when Gram work can amortize a search and expansion."""
    if p.depth != 2 or not len(p.src):
        return None
    # Per-slot expansion is linear in width. A full site Gram is quadratic.
    # Use the row-weighted width so one busy receiver is not diluted by
    # many small environments, or charged at its width for every site.
    pairs = sum(w * w for w in p.counts[2])
    if pairs >= 32 * p.total[2]:
        return REDUCE
    return None


def sign_group(c, p, cls=Group):
    """Bound the search, composition table and simultaneous host indices."""
    if p.depth != 2 or not len(p.src):
        raise Unsupported("expected two nonempty MACE interactions")
    # Arbitrary-precision comparisons of dyadic coordinates, then order^2
    # compositions of permutations and integer affine lifts.
    cap = math.isqrt((1 << 20) // p.n)
    g = cls(c, "signs", cap=cap, sign_checks=1 << 20)
    if g.order < 2:
        raise Unsupported("no reducing signed action")
    # Decoding, sorting and checking permutations, edge coordinates, and
    # incoming links. The temporary dense lookup spans a *single* receiver.
    if index_bytes(p, g) > 128 << 20:
        raise Unsupported("signed index workspace")
    return g


def index_bytes(p, g):
    links = int(np.asarray(p.counts[1])[p.src].sum())
    return 4 * p.N + 128 * (g.order * (len(p.src) + p.total[2]) + links)


def work(p, s):
    """Count the actual left rows and the *uncompressed* Gram columns."""
    full = sum(w * w for counts in p.counts[1:] for w in counts)
    pairs = sum(len(f.rep) * f.size for f in s.frames.values())
    rows = sum(len(f.rep) for f in s.frames.values())
    return {
        "rows": rows,
        "pairs": pairs,
        "saved_rows": p.total[1] + p.total[2] - rows,
        "saved_pairs": full - pairs,
        "saved_edges": len(p.src) - len(s.rep),
        "saved_sites": p.n - len(s.g.rep),
        "lift": p.length * s.g.order,
    }


def _orders(irreps):
    if irreps is None or any(
        getattr(ir, "l", 4) > 3 or getattr(ir, "p", None) != (-1) ** ir.l for _, ir in irreps
    ):
        raise Unsupported("expected natural angular parity through degree three")
    return sectors(irreps)


def inspected(buffers, required):
    """The exact set of magnetic buffers must match the native path inventory."""
    found = Counter()
    products = {
        f"products.{layer}.symmetric_contractions.contractions.{i}.U_matrix_{d}"
        for layer in (0, 1)
        for i in range(2 - layer)
        for d in (1, 2, 3)
    }
    for name, data, orders in buffers:
        if name.startswith("interactions.1.conv_tp.") and certify.BASIS.search(name):
            found[tuple(v[0] for v in orders)] += 1
        elif name in products:
            products.remove(name)
        else:
            raise Unsupported("unrecognized MACE angular constant")
        if (
            data.shape[: len(orders)] != tuple(sum(2 * l + 1 for l in leg) for leg in orders)
            or not 0 < math.prod(data.shape) <= 1 << 20
        ):
            raise Unsupported("invalid stored coupling dimensions or values")
        yield name, data, orders
    if found != required or products:
        raise Unsupported("incomplete angular covariance certificate")


def _couplings(model, required):
    """Nonzero entries must have trivial character on every generating sign.

    The two proper sign generators and inversion generate all eight signs.
    No threshold or reference Clebsch-Gordan coefficients are used.
    """
    for name, data, orders in inspected(certify.stored_couplings(model), required):
        if not np.isfinite(data).all():
            raise Unsupported("invalid stored coupling dimensions or values")
        nonzero = np.nonzero(data)
        if not nonzero[0].size:
            raise Unsupported("empty signed angular coupling")
        value = np.ones((3, len(nonzero[0])), dtype=np.int8)
        for coords, leg in zip(nonzero, orders):
            law = np.concatenate(
                [
                    np.array(
                        [certify.monomial(l, q)[1] for q in certify.D2[1:3]]
                        + [np.full(2 * l + 1, (-1) ** l)],
                        dtype=np.int8,
                    )
                    for l in leg
                ],
                axis=1,
            )
            value *= law[:, coords]
        if np.any(value != 1):
            raise Unsupported(f"signed action forbidden by {name}")


def covariance(model, *, verify=_couplings):
    h = model.spherical_harmonics
    angular = [(1, i) for i in range(4)]
    if (
        _orders(getattr(h, "irreps_in", None)) != [(1, 1)]
        or _orders(getattr(h, "irreps_out", None)) != angular
        or list(getattr(h, "_ls_list", ())) != [0, 1, 2, 3]
        or not getattr(h, "normalize", False)
        or getattr(h, "normalization", None) != "component"
    ):
        raise Unsupported("unqualified spherical harmonics")
    # The signed tape uses OMAT's diagonal scalar readout. A function
    # mixing scalar channels can be covariant without having diagonal
    # curvature, so establish pointwise action separately before AD.
    activation = getattr(model.readouts[-1], "non_linearity", None)
    acts = getattr(activation, "acts", ())
    if len(acts) != 1 or not any(
        getattr(acts[0], "f", None) is fn
        for fn in (F.silu, F.gelu, F.softplus, F.relu, torch.sigmoid, torch.tanh)
    ):
        raise Unsupported("unqualified signed MACE readout activation")
    expected = Counter()
    paths = []
    for k, (layer, prod) in enumerate(zip(model.interactions, model.products, strict=True)):
        tp = layer.conv_tp
        spec = layout(tp)
        paths.append(spec)
        incoming = [(128, i) for i in range(1 + k)]
        feature = [(128, i) for i in range(4)]
        outgoing = [(128, i) for i in range(2 - k)]
        readout = getattr(model.readouts[k], "linear_1" if k else "linear", None)
        connection = (tp.irreps_out, getattr(layer.linear, "irreps_in", None))
        if not all(callable(getattr(leg, "simplify", None)) for leg in connection):
            raise Unsupported("opaque signed MACE product")
        # A fresh fit can store adjacent copies of the same irrep as
        # separate paths. Simplification preserves the channel order.
        before, after = (leg.simplify() for leg in connection)
        if (
            not spec.compiled
            or (spec.inputs, spec.outputs, len(spec.paths)) != ((1, 16, 4), (4, 40, 10))[k]
            or _orders(tp.irreps_in1) != incoming
            or _orders(tp.irreps_in2) != angular
            or _orders(layer.linear_up.irreps_in) != incoming
            or _orders(layer.linear_up.irreps_out) != incoming
            or before != after
            or _orders(layer.linear.irreps_out) != feature
            or _orders(layer.skip_tp.irreps_in1) != (incoming if k else feature)
            or _orders(layer.skip_tp.irreps_out) != (outgoing if k else feature)
            or _orders(prod.linear.irreps_in) != outgoing
            or _orders(prod.linear.irreps_out) != outgoing
            or _orders(getattr(readout, "irreps_in", None)) != outgoing
            or any(l for _, l in _orders(getattr(readout, "irreps_out", None)))
            or any(
                op.correlation != 3 for op in prod.symmetric_contractions.contractions.children()
            )
        ):
            raise Unsupported("unqualified signed MACE product")
        _orders(tp.irreps_out)
        for ins in tp.instructions:
            key = (
                tp.irreps_in1[ins.i_in1][1].l,
                tp.irreps_in2[ins.i_in2][1].l,
                tp.irreps_out[ins.i_out][1].l,
            )
            if min(key) > 0:
                expected[key] += 1
    verify(model, expected)
    return paths[1]


def _signs(g, sectors):
    x = torch.ones(sum(m * (2 * l + 1) for m, l in sectors), dtype=torch.float64)
    return torch.stack([rotate(g, op, x, sectors) for op in range(g.order)])


class CartesianSlots:
    """Retain all three Cartesian rows of each signed slot on the device."""

    def __init__(self, g, p, k, i):
        stabilizer = g.stabilizer[i]
        labels = p.orders[k][i]
        perms = slot_perms(p, g, i, labels, stabilizer)
        unit = int(np.flatnonzero(stabilizer == g.unit)[0])
        self.rep, self.owner, trans = representatives(perms, unit)
        self.transport = stabilizer[trans]
        self.multiplicity = g.order // len(stabilizer)
        self.size = len(labels)
        # slot_perms checks every operation in the stabilizer. Check the
        # remaining images of this receiver as well.
        if len(stabilizer) != g.order:
            g.mapping(p, k, i, np.flatnonzero(g.pi[:, i] != i))


class Layout:
    """Align edge representatives with the first-shell prefix of each receiver."""

    def __init__(self, c, p, group, *, directions=True):
        self.split = None
        group, maps, coords = group.evaluated_edges(c, p)
        signs = group.Q.diagonal(axis1=1, axis2=2)
        if np.any(abs(signs) != 1):
            raise Unsupported("diagonal signs required for signed MACE")
        self.g = g = group
        self.q = torch.tensor(signs.copy())
        self.frames = {}
        self.pick = {}
        chosen = []
        for i in g.rep:
            for k in (1, 2):
                if directions:
                    g.mapping(p, k, i, np.arange(g.order))
                    self.frames[k, i] = SlotFrame(g, p, k, i)
                else:
                    self.frames[k, i] = CartesianSlots(g, p, k, i)
            old, cur = self.frames[1, i], self.frames[2, i]
            cols = p.gather(1, i)[0]
            if (
                not np.array_equal(np.sort(cols), np.arange(1, old.size))
                or directions
                and not np.array_equal(cols, p.gather(2, i)[0])
                or not directions
                and not np.array_equal(p.orders[1][i], p.orders[2][i][: old.size])
                or old.rep[0] != 0
                or not np.array_equal(cur.rep[: len(old.rep)], old.rep)
                or directions
                and not torch.equal(cur.seeds[: len(old.rep)], old.seeds)
                or directions
                and not torch.equal(cur.chosen[: old.width], old.chosen)
            ):
                raise Unsupported("signed receiver prefix mismatch")
            pick = self.pick[i] = np.argsort(cols)[old.rep[1:] - 1]
            chosen.extend(p.edges[i][pick])
        self.rep = rep = np.array(chosen, dtype=np.int64)
        # Keep the certified FP64 displacements. Recomputing the matrix
        # product on a device can change the order of operations.
        self.vectors = torch.as_tensor(coords[rep])
        # A slot stabilizer may map the same representative onto one edge
        # several times. Pick a transporter and count physical edges only.
        images = maps[:, rep]
        targets, first = np.unique(images, return_index=True)
        if not np.array_equal(targets, np.arange(len(p.src))):
            raise Unsupported("incomplete signed edge coverage")
        leg, owner = np.divmod(first, len(rep))
        leg[rep] = g.unit
        if not np.all(owner[images] == np.arange(len(rep))) or not np.array_equal(
            maps[leg, rep[owner]], targets
        ):
            raise Unsupported("incomplete signed edge orbits")
        self.leg = torch.as_tensor(leg)
        self.owner = torch.as_tensor(owner)
        self.row = torch.as_tensor(g.owner[p.dst[rep]])
        self.col = torch.as_tensor(g.owner[p.src[rep]])
        self.sites = torch.tensor(np.bincount(g.owner), dtype=torch.float64)
        self.edges = torch.tensor(np.bincount(owner), dtype=torch.float64)
        self.local = self.edges / self.sites[self.row]
        if not torch.equal(self.local, self.local.round()):
            raise Unsupported("nonintegral local multiplicity")
        self.lift = g.transport[p.src[rep]]

    def bind(self, model):
        """Diagonal projectors of each receiver stabilizer, including Cartesian legs."""
        g = self.g

        def mean(x):
            return torch.stack([x[g.stabilizer[i]].mean(0) for i in g.rep])

        self.cartesian = mean(self.q)
        self.vector = self.cartesian[self.col] * self.q[self.lift]
        self.angular = _signs(g, [(1, l) for l in range(4)])[self.leg]
        self.primal = []
        self.tangent = []
        for layer in model.interactions:
            signs = _signs(g, sectors(layer.conv_tp.irreps_out))
            self.primal.append(mean(signs))
            self.tangent.append(mean(self.q[:, :, None] * signs[:, None]))

    def gather(self, x, k):
        h = x[self.col]
        if k:
            v = h[:, 128:].reshape(len(h), 128, 3) * self.vector[:, None]
            h = torch.cat((h[:, :128], v.flatten(1)), 1)
        return h

    def sum(self, x):
        y = x * self.local.view(-1, *([1] * (x.ndim - 1)))
        return x.new_zeros(len(self.sites), *x.shape[1:]).index_add_(0, self.row, y)


def prepare(net, c, p, method):
    if (
        method not in (SIGNED, REDUCE)
        or net.device.type != "cpu"
        or net.product_layout == "portable"
        or p.depth != 2
        or p.total[1] > 65536
        or p.degree > 4096
        or cpu.library() is None
    ):
        raise Unsupported("outside signed MACE CPU budget")
    group = sign_group(c, p)
    s = Layout(c, p, group)
    group = s.g
    # cpu.links sees the full first-shell packet, but only one receiver's
    # edges and representative targets at once. Host workspace bounds links.
    if max(len(f.rep) for f in s.frames.values()) > 2048 or p.degree * max(p.counts[1]) > 1048576:
        raise Unsupported("signed receiver packet")
    # Allow three dense tables, persistent sender and skip rows, and the
    # larger of the reduced reverse tape or a site's uncompressed factors.
    tape = (768 << 10) * len(s.rep) + (12 << 20) * len(group.rep)
    factors = 24 * max(p.counts[2]) * (5120 + 6 * 2048)
    if 216 * p.length + 24 * p.total[1] * 1024 + max(tape, factors) > 512 << 20:
        raise Unsupported("signed MACE work estimate")
    costs = work(p, s)
    full = sum(w * w for counts in p.counts[1:] for w in counts)
    # A sign changing only empty dimensions can have a large group but
    # save no contractions. Also avoid expansive, mostly empty grid lifts.
    if 3 * costs["saved_pairs"] < full or 256 * costs["saved_pairs"] < costs["lift"]:
        raise Unsupported("insufficient signed MACE reuse")
    s.plan = covariance(net.model)
    # A signed representative has a single physical edge adjoint, just
    # like a full-list edge. Keep the wide derivative when the additional
    # angular coefficients and narrow Jacobians would exhaust the budget.
    split_bytes = (64 << 20) + 24 * (16 + 14 * 128 + 2) * len(s.rep)
    if 216 * p.length + 24 * p.total[1] * 1024 + max(tape + split_bytes, factors) <= 512 << 20:
        s.split = Split(layouts(net, p), contraction=cpu.split)
    s.bind(net.model)
    return s
