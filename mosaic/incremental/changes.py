"""Exact edit detection and structural validity on signed periodic message graphs."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from mosaic import Crystal

from .labels import Walk


class Unsupported(ValueError):
    """Ineligibility established before any numerical derivative is attempted."""


def identities(count: int, ids: Iterable[int] | None = None) -> tuple[int, ...]:
    """Atom identities persist across a reindexing. The default is row order."""
    if ids is None:
        return tuple(range(count))
    items = tuple(ids)
    if len(items) != count or any(
        not isinstance(i, (int, np.integer))
        or isinstance(i, (bool, np.bool_))
        or not 0 <= int(i) < 2**63
        for i in items
    ):
        raise ValueError("expected one nonnegative int64 identity per atom")
    result = tuple(map(int, items))
    if len(set(result)) != count:
        raise ValueError("atom identities must be unique")
    return result


def crystal(atoms) -> Crystal:
    return atoms if isinstance(atoms, Crystal) else Crystal.from_ase(atoms)


def snapshot(c: Crystal) -> Crystal:
    # Crystal normally exposes read-only arrays. The external caller still
    # owns their storage and can change NumPy flags on those arrays.
    return Crystal(c.cell, c.positions, c.numbers, c.masses)


@dataclass(frozen=True)
class Changes:
    moved: frozenset[int]
    substituted: frozenset[int]
    masses: frozenset[int]
    inserted: frozenset[int]
    deleted: frozenset[int]
    lattice: bool

    @property
    def inputs(self):
        # Mass is only used by the consumer of unweighted Cartesian blocks.
        return self.moved | self.substituted | self.inserted | self.deleted


def detect(before, after, *, old_ids=None, new_ids=None) -> Changes:
    """Exact Cartesian comparison in the supplied gauge. Never guess an assignment."""
    a, b = crystal(before), crystal(after)
    old = {x: i for i, x in enumerate(identities(len(a), old_ids))}
    new = {x: i for i, x in enumerate(identities(len(b), new_ids))}
    if len(a) != len(b) and new_ids is None:
        raise Unsupported("supply stable ids for an insertion or deletion")
    common = old.keys() & new.keys()
    return Changes(
        frozenset(
            x for x in common if not np.array_equal(a.positions[old[x]], b.positions[new[x]])
        ),
        frozenset(x for x in common if a.numbers[old[x]] != b.numbers[new[x]]),
        frozenset(x for x in common if a.masses[old[x]] != b.masses[new[x]]),
        frozenset(new.keys() - old.keys()),
        frozenset(old.keys() - new.keys()),
        not np.array_equal(a.cell, b.cell),
    )


class Frame:
    """Release support plus stable signed occurrences in the receiver frame.

    The numerical kernels work in ordinary zero-based rows. Keys in all
    cross-frame caches are persistent identities, independent of row numbers.
    """

    def __init__(self, backend, atoms, ids=None):
        self.crystal = c = snapshot(crystal(atoms))
        self.ids = identities(len(c), ids)
        self.index = {u: i for i, u in enumerate(self.ids)}
        self.n = len(c)
        self.model = backend
        self.plan, self.gap = backend._support(c)
        p = self.plan
        self.depth = p.depth
        self.walk = Walk(self.n, p.src, p.dst, p.S, p.depth)
        if sum(map(len, self.walk.down)) != len(p.src):
            raise ValueError("duplicate signed edge")
        self.types = np.asarray([backend.species[z] for z in c.numbers], dtype=np.int64)
        self.vectors = c.positions[p.src] - c.positions[p.dst] - p.S @ c.cell
        if not np.isfinite(self.vectors).all():
            raise ValueError("invalid bond geometry")
        self.incoming = {}
        self.edges = {}
        self.outgoing = {u: set() for u in self.ids}
        keys = [
            (self.ids[j], -x, -y, -z)
            for j, (x, y, z) in zip(p.src.tolist(), p.S.tolist(), strict=True)
        ]
        for i, u in enumerate(self.ids):
            edges = sorted(p.edges[i].tolist(), key=keys.__getitem__)
            slots = tuple(keys[e] for e in edges)
            self.incoming[u] = slots
            self.edges[u] = np.array(edges, dtype=np.int64)
            for v, *_ in slots:
                self.outgoing[v].add(u)

    def slots(self, uid, layer=None):
        """Lifted input labels of a root, center first, in release order."""
        k = self.depth if layer is None else layer
        site, shift = self.plan.decode(self.plan.orders[k][self.index[uid]])
        return np.column_stack((np.asarray(self.ids, np.int64)[site], shift))

    def rows(self, uids):
        return np.fromiter((self.index[uid] for uid in uids), dtype=np.int64)

    def predecessors(self, roots):
        """Receiver prefix and all sender identities in this graph."""
        found = self.index.keys() & set(roots)
        return found | {v for i in found for v, *_ in self.incoming[i]}

    def expand(self, sites):
        return {v for u in sites for v in self.outgoing.get(u, ())}


@dataclass(frozen=True)
class Impact:
    changes: Changes
    edge_receivers: frozenset[int]
    forward: tuple[frozenset[int], ...]
    reverse: tuple[frozenset[int], ...]
    inserted_edges: int
    deleted_edges: int

    @property
    def roots(self):
        return self.forward[-1]

    def stats(self):
        return {
            "moved": sorted(self.changes.moved),
            "substituted": sorted(self.changes.substituted),
            "masses": sorted(self.changes.masses),
            "inserted": sorted(self.changes.inserted),
            "deleted": sorted(self.changes.deleted),
            "edge_receivers": sorted(self.edge_receivers),
            "edges_added": self.inserted_edges,
            "edges_lost": self.deleted_edges,
            "dirty_forward": list(map(len, self.forward)),
            "dirty_adjoint": list(map(len, self.reverse)),
            "roots": sorted(self.roots),
        }


def affected(a: Frame, b: Frame) -> Impact:
    """Dirty maps and potential primitive-adjoint dependencies, both graphs.

    Sets are conservative. They are never a license to reuse a contracted
    derivative across a change of the objective (e.g. a partial root sum).
    """
    if a.model is not b.model or a.depth != b.depth:
        raise Unsupported("backend identity or depth changed")
    changes = detect(a.crystal, b.crystal, old_ids=a.ids, new_ids=b.ids)
    if changes.lattice:
        raise Unsupported("changed lattice")
    different = set()
    added = lost = 0
    for uid in a.index.keys() | b.index.keys():
        old, new = a.incoming.get(uid, ()), b.incoming.get(uid, ())
        if old != new:
            different.add(uid)
            added += len(set(new) - set(old))
            lost += len(set(old) - set(new))
    forward = [changes.inputs]
    for _ in range(a.depth):
        prev = forward[-1]
        forward.append(frozenset(prev | different | a.expand(prev) | b.expand(prev)))
    reverse = [frozenset()] * (a.depth + 1)
    reverse[-1] = changes.inserted | changes.deleted
    for k in reversed(range(1, a.depth + 1)):
        active = forward[k] | reverse[k]
        reverse[k - 1] = frozenset(a.predecessors(active) | b.predecessors(active))
    return Impact(changes, frozenset(different), tuple(forward), tuple(reverse), added, lost)
