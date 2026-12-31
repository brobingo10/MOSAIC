"""Actions on rooted periodic images and stable, minimal Cartesian probes.

The action is chosen by the admitted energy law. Nothing here decides that
a crystal symmetry is a symmetry of a checkpoint.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from . import Unsupported
from .lattice import dyadics, inv3, rational_affine, table_for


def bond_vectors(c, p):
    """FP64 sender minus receiver in the receiver's frame, in evaluation order."""
    vectors = c.positions[p.src] - c.positions[p.dst] - p.S @ c.cell
    if not np.isfinite(vectors).all():
        raise Unsupported("nonfinite directed bond vectors")
    return vectors


def _sign_maps(c, proper, quarter=False, *, anchor=0):
    # For these subgroups all feature actions can be encoded with signs.
    A, x = dyadics(c.cell, c.positions)
    adj, det = inv3(A)
    f = x @ adj
    labels = {tuple(t): i for i, t in enumerate(f % det)}
    if len(labels) != len(x):
        raise ValueError("coincident sites")
    z = c.numbers
    from .certify import QUARTER

    for signs, turn in product(product((1, -1), repeat=3), range(1 + int(quarter))):
        if proper and np.prod(signs) < 0:
            continue
        Q = np.diag(signs)
        if turn:
            Q = Q @ QUARTER
        w = A @ Q.T @ adj
        if np.any(w % det):
            continue
        W = w // det
        y = f @ W
        witness = (anchor + 1) % len(z)
        for i in np.flatnonzero(z == z[anchor]):
            # Most trial origins in a large disordered basis already fail
            # at one other atom. A successful probe is never a certificate.
            key = tuple((y[witness] + f[i] - y[anchor]) % det)
            image = labels.get(key)
            if image is None or z[image] != z[witness]:
                continue
            t = y + f[i] - y[anchor]
            pi = np.array([labels.get(tuple(r), -1) for r in t % det])
            if np.any(pi < 0) or not np.array_equal(z[pi], z):
                continue
            b = (t - f[pi]) // det
            if not np.array_equal(x @ Q.T + x[i] - x[anchor] @ Q.T, x[pi] + b @ A):
                raise ArithmeticError("incorrect signs or lifts")
            # table_for uses the image of site zero as the affine origin,
            # regardless of which species was used to enumerate the maps.
            b = b - b[0]
            if max(np.abs(W).flat) >= 10**7 or max(np.abs(b).flat) >= 10**7:
                raise Unsupported("large affine indices")
            yield Q.astype(float), W.astype(np.int64), pi, b.astype(np.int64)


class Group:
    """Exact crystal isometries modulo lattice translations, row convention."""

    def __init__(self, c, kind="metric", *, cap=256, sign_checks=None):
        # A valid map sends the anchor to another site of its species.
        # Price all candidate images, even when a witness can reject early.
        counts = np.bincount(c.numbers)[c.numbers]
        anchor = int(counts.argmin())
        trials = 48 if kind == "metric" else 16 if kind.endswith("axes") else 8
        if kind.startswith("proper_"):
            trials //= 2
        limit = (1 << 20) if sign_checks is None else sign_checks
        if kind != "identity" and trials * len(c) * int(counts[anchor]) > limit:
            raise Unsupported(
                "signed affine search budget" if kind == "signs" else "affine search budget"
            )
        if kind == "metric":
            ops = rational_affine(c.cell, c.positions, c.numbers, anchor=anchor)
        elif kind in ("proper_signs", "signs", "proper_axes", "axes"):
            ops = _sign_maps(c, kind.startswith("proper_"), kind.endswith("axes"), anchor=anchor)
        elif kind == "identity":
            ops = [
                (
                    np.eye(3),
                    np.eye(3, dtype=int),
                    np.arange(len(c)),
                    np.zeros((len(c), 3), dtype=int),
                )
            ]
        else:
            raise ValueError(kind)
        entries = []
        for op in ops:
            if len(entries) >= min(cap, 512):
                raise Unsupported("too many affine operations")
            # Five live copies of each int64 permutation and 3-vector lift
            # cover stacking, indexing and composition in table_for.
            if 160 * (len(entries) + 1) * len(c) > 128 << 20:
                raise Unsupported("affine action workspace")
            entries.append(op)
        self._assign(entries, kind)

    def subgroup(self, mask):
        if (
            mask.shape != (self.order,)
            or not mask[self.unit]
            or not np.all(mask[self.table[np.ix_(mask, mask)]])
        ):
            raise ArithmeticError("candidate subgroup is not closed")
        subset = Group.__new__(Group)
        subset._assign(
            [(self.Q[i], self.W[i], self.pi[i], self.b[i]) for i in np.flatnonzero(mask)], self.kind
        )
        return subset

    def _assign(self, entries, kind):
        self.Q, self.W, self.pi, self.b = map(np.stack, zip(*entries, strict=True))
        self.unit, self.table = table_for(self.W, self.pi, self.b)
        self.kind, self.order = kind, len(entries)
        self.rep, self.owner, self.transport = representatives(self.pi, self.unit)
        self.stabilizer = {i: np.flatnonzero(self.pi[:, i] == i) for i in self.rep}
        self._frames = {}
        self.duals = {}

    def frame(self, ops):
        key = tuple(ops)
        if key not in self._frames:
            self._frames[key] = cartesian_frame(self.Q[ops], self.W[ops], ops)
        return self._frames[key]

    def apply(self, op, root, sites, shifts):
        pi, b = self.pi[op], self.b[op]
        return pi[sites], shifts @ self.W[op] + b[sites] - b[root]

    def edge_permutations(self, p):
        """Require bijections on the actual directed graph, including self images."""
        key = {
            (int(i), int(j), *map(int, r)): k
            for k, (i, j, r) in enumerate(zip(p.dst, p.src, -p.S, strict=True))
        }
        if len(key) != len(p.src):
            raise Unsupported("parallel identical bonds")
        maps = np.empty((self.order, len(key)), dtype=np.int64)
        for g in range(self.order):
            j, t = self.apply(g, p.dst, p.src, -p.S)
            maps[g] = [
                key.get((i, s, *r), -1) for i, s, r in zip(self.pi[g, p.dst], j, t, strict=True)
            ]
        if not np.all(np.sort(maps, axis=1) == np.arange(len(key))):
            raise Unsupported("graph not preserved")
        return maps

    def evaluated_edges(self, c, p):
        """Restrict signed Cartesian actions to the evaluated directed bonds.

        Exact dyadic site symmetry need not preserve the FP64 subtraction
        across a cell face. Signed coordinate permutations act without
        rounding, so the maps preserving the resulting vectors form a
        subgroup. Rebuild its site orbits before any local compression.
        """
        if self.kind not in ("signs", "proper_signs", "axes", "proper_axes"):
            raise Unsupported("expected signed Cartesian permutations")
        if np.any(c.numbers[self.pi] != c.numbers):
            raise Unsupported("directed bond action changes species")
        maps = self.edge_permutations(p)
        coords = bond_vectors(c, p)
        # Check one operation at a time. No order x edges x 3 workspace.
        exact = np.empty(self.order, dtype=bool)
        for g, q in enumerate(self.Q):
            exact[g] = np.array_equal(coords[maps[g]], coords @ q.T)
        if exact.sum() < 2:
            raise Unsupported("physical edge coordinates have no reducing exact action")
        if exact.all():
            return self, maps, coords
        return self.subgroup(exact), maps[exact], coords

    def mapping(self, p, k, i, ops):
        """Input slots of i map to slots of pi(i), possibly a different receiver."""
        labels = p.orders[k][i]
        sites, r = p.decode(labels)
        rows = []
        for g in ops:
            dest = p.orders[k][self.pi[g, i]]
            a, t = self.apply(g, i, sites, r)
            if np.any(np.abs(t) > p.span):
                raise ArithmeticError("image outside label box")
            query = a + (t @ p.mult) * p.n
            order = np.argsort(dest)
            if not np.array_equal(np.sort(query), dest[order]):
                raise ArithmeticError("support not preserved")
            rows.append(order[np.searchsorted(dest[order], query)])
        return np.stack(rows)

    def _chain(self):
        """Coset representatives from stabilizing one datum at a time.

        The zero-site image, index orientation and three oriented lattice
        rows separate all affine classes, even in a nonprimitive input.
        """
        active = np.arange(self.order)
        steps = []
        parity = np.rint(np.linalg.det(self.Q)).astype(int)
        labels = [self.pi[:, 0, None], parity[:, None]]
        for w in self.W.transpose(1, 0, 2):
            sign = np.sign(w[np.arange(self.order), np.argmax(abs(w), axis=1)])
            labels.extend([w * sign[:, None], w])
        for image in labels:
            _, idx = np.unique(image[active], axis=0, return_index=True)
            if len(idx) <= 1:
                continue
            fixed = active[np.all(image[active] == image[self.unit], axis=1)]
            chosen = [i for i in active[idx] if i not in fixed]
            cosets = self.table[np.ix_([self.unit, *chosen], fixed)]
            if not np.array_equal(np.sort(cosets.ravel()), active):
                raise ArithmeticError("incomplete subgroup chain")
            steps.append(chosen)
            active = fixed
        if len(active) != 1 or active[0] != self.unit:
            raise ArithmeticError("undetected nonidentity isometry")
        return steps[::-1]

    def average(self, p, grid):
        """Factored group sum, retaining the identity term in place."""
        if self.order <= 1:
            return
        if grid.is_cuda:
            # One host lift of the accumulated grid. No conversion of feature packets.
            host = grid.cpu()
            self.average(p, host)
            grid.copy_(host)
            return
        data = grid.numpy().reshape(-1, 3, 3)
        for ops in (
            self._chain() if self.order > 4 else [[g for g in range(self.order) if g != self.unit]]
        ):
            active = np.flatnonzero(np.any(data, axis=(1, 2)))
            if not len(active):
                return
            values = data[active]
            # Freeze all active source values before adding any image of
            # this subgroup. A tile-local source copy would alias later tiles.
            for pos in range(0, len(values), 32768):
                ids = active[pos : pos + 32768]
                src = values[pos : pos + 32768]
                i, j = ids // (p.n * p.size), ids % p.n
                r = ((ids // p.n % p.size)[:, None] // p.out_mult) % p.out_dims - p.ranges
                for g in ops:
                    b, t = self.apply(g, i, j, r)
                    if np.any(np.abs(t) > p.ranges):
                        raise ArithmeticError("outside ordered grid")
                    dest = (self.pi[g, i] * p.size + p.size // 2 + t @ p.out_mult) * p.n + b
                    Q = self.Q[g]
                    data[dest] += Q @ src @ Q.T
        data /= self.order

    def average_direct(self, p, grid):
        """Reynolds lift of weighted ordered contributions, before finalization."""
        data = grid.numpy().reshape(-1, 3, 3)
        active = np.flatnonzero(np.any(data, axis=(1, 2)))
        if not len(active) or self.order == 1:
            return
        for low in range(0, len(active), 32768):
            # All partial values must be read before writing any transformed image.
            # Chunk the source in a separate output buffer on large inputs.
            if low == 0:
                out = np.zeros_like(data)
            idx = active[low : low + 32768]
            src = data[idx]
            i, j = idx // (p.n * p.size), idx % p.n
            r = ((idx // p.n % p.size)[:, None] // p.out_mult) % p.out_dims - p.ranges
            for g, Q in enumerate(self.Q):
                b, t = self.apply(g, i, j, r)
                if np.any(np.abs(t) > p.ranges):
                    raise ArithmeticError("transformed block outside output")
                dest = (self.pi[g, i] * p.size + p.size // 2 + t @ p.out_mult) * p.n + b
                # Each action is injective on the integer grid.
                out[dest] += Q @ src @ Q.T
        np.divide(out, self.order, out=data)


def representatives(permutations, unit):
    """Canonical source, source row and transporter to each destination."""
    root = np.min(permutations, axis=0)
    rep, owner = np.unique(root, return_inverse=True)
    owner = owner.reshape(-1)
    ids = np.arange(len(root))
    trans = np.argmax(permutations[:, root] == ids, axis=0)
    trans[rep] = unit
    if not np.array_equal(permutations[trans, root], ids):
        raise ArithmeticError("incomplete orbit")
    return rep, owner, trans


@dataclass(frozen=True)
class Frame:
    seeds: np.ndarray  # k x 3
    op: np.ndarray  # transformations for three reconstructed directions
    lane: np.ndarray
    inverse: np.ndarray  # inverse of stacked Q_op v_lane rows


def cartesian_frame(Q, W, ops):
    """Use only three transported observations, with a condition test.

    exact projective count. Here the dual comes from a selected
    basis instead of whitening all group observations. No projection of rows.
    """
    flat = W.reshape(-1, 9)
    norm = np.sign(flat[np.arange(len(W)), np.argmax(abs(flat), axis=1)])
    count = len(set(map(tuple, flat * norm[:, None])))
    k = 3 if count == 1 else 2 if count == 2 else 1
    identity = int(np.flatnonzero((W == np.eye(3, dtype=int)).all(axis=(1, 2)))[0])
    if k == 3:
        return Frame(np.eye(3), np.repeat(ops[identity], 3), np.arange(3), np.eye(3))
    # Try sparse seeds first. All three pivots are chosen in the same orbit span.
    for seed in (
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]]),
        np.array([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0]]),
        np.array([[1.0, 2.0, 3.0], [3.0, 1.0, -2.0]]),
        np.array([[3.0, -1.0, 2.0], [1.0, -2.0, -2.0]]),
    ):
        seeds = seed[:k]
        candidates = (Q @ seeds.T).transpose(0, 2, 1).reshape(-1, 3)
        first = k * identity
        cross = np.cross(candidates[first], candidates)
        second = np.argmax(np.sum(cross**2, axis=1))
        third = np.argmax(abs(candidates @ cross[second]))
        rows = np.array([first, second, third])
        square = candidates[rows]
        if np.linalg.cond(square) < 5.0:
            return Frame(seeds, ops[rows // k], rows % k, np.linalg.inv(square))
    # A bounded search never justifies an unstable inverse.
    return Frame(np.eye(3), np.repeat(ops[identity], 3), np.arange(3), np.eye(3))
