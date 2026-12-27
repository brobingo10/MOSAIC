"""Site-energy contributions, assembly, and a checked two-sided table update."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass

import numpy as np

from mosaic import IFCs

from .changes import snapshot
from .masked import Group
from .root_jet import Partial
from .table import Table, pair_rows


@dataclass(frozen=True)
class Term:
    """All displacements of one lifted root, before binning by relative shift."""

    slots: np.ndarray  # stable identity, Tx, Ty, Tz
    energy: float
    forces: np.ndarray
    blocks: np.ndarray

    def __post_init__(self):
        n = len(self.slots)
        if (
            self.slots.shape != (n, 4)
            or self.slots.dtype != np.int64
            or n == 0
            or len(set(map(tuple, self.slots.tolist()))) != n
            or self.forces.shape != (n, 3)
            or self.blocks.shape != (n, n, 3, 3)
        ):
            raise ValueError("invalid local derivative support")
        if not math.isfinite(self.energy) or any(
            a.dtype != np.float64 or not np.isfinite(a).all() for a in (self.forces, self.blocks)
        ):
            raise ArithmeticError("invalid derivative precision or nonfinite root")
        for array in (self.slots, self.forces, self.blocks):
            array.flags.writeable = False

    @property
    def bytes(self):
        return 8 + self.slots.nbytes + self.forces.nbytes + self.blocks.nbytes


def _piece(frame, roots):
    """Use ordered pair labelling. Sum duplicate force rows first."""
    forces = np.zeros((frame.n, 3))
    blocks, labels, energies = [], [], []
    for uid, term in roots.items():
        slots = term.slots
        if tuple(slots[0]) != (uid, 0, 0, 0):
            raise ArithmeticError("wrong center or mismatched cached origin")
        rows = frame.rows(slots[:, 0].tolist())
        np.add.at(forces, rows, term.forces)
        labels.append(pair_rows(rows[None], slots[None, :, 1:]).reshape(-1, 5))
        blocks.append(term.blocks.reshape(-1, 3, 3))
        energies.append(term.energy)
    return Partial(
        np.arange(frame.n),
        np.concatenate(labels),
        np.concatenate(blocks),
        math.fsum(energies),
        forces,
    )


def _insert(table, frame, terms, sign=1):
    if not terms.keys():
        return
    piece = terms.contribution if isinstance(terms, Group) else _piece(frame, terms)
    table.add(piece, sign)
    # Every contribution evaluated in this frame must have structural support.
    if table.removed:
        raise ArithmeticError("out-of-support local image label")


class Binding:
    """Reuse table and signed addresses for a proven fixed graph.

    All numerical accumulations are private. A binding never caches force or
    curvature data. Atom and bond order are part of the proof.
    """

    def __init__(self, frame, partition=None):
        t = Table(frame)
        self.ids = frame.ids
        self.incoming = frame.incoming
        self.template = t
        t.p = t.X = t.forces = None
        self.entries = {}
        self.bytes = t.labels.bytes
        if partition is not None:
            for uid, term in partition.items():
                self.entries[uid] = entry = self._entry(frame, uid, term.slots)
                self.bytes += sum(a.nbytes for a in entry)

    def matches(self, frame):
        return self.ids == frame.ids and self.incoming == frame.incoming

    def table(self, frame, base=None):
        if not self.matches(frame):
            raise ValueError("attempted to reuse addresses across a graph change")
        t = copy(self.template)
        t.p = frame
        t.E, t.removed = [], {}
        if base is None:
            t.X = np.zeros((len(t.labels), 3, 3))
            t.forces = np.zeros((frame.n, 3))
        else:
            if base.plan.labels is not t.labels:
                raise ArithmeticError("incompatible anchor table")
            t.X = base.X.copy()
            t.forces = base.forces.copy()
            t.E.append(base.energy)
        return t

    def _entry(self, frame, uid, slots):
        if tuple(slots[0]) != (uid, 0, 0, 0):
            raise ArithmeticError("incorrect root address")
        rows = frame.rows(slots[:, 0].tolist())
        arcs = pair_rows(rows[None], slots[None, :, 1:]).reshape(-1, 5)
        where = self.template.where
        ids = np.fromiter((where[tuple(r)] for r in arcs.tolist()), np.int64, len(arcs))
        return slots.copy(), rows, ids

    def assemble(self, frame, terms):
        """Positive partition sum, with no repeated subtractive updates."""
        if terms.keys() != frame.index.keys() or terms.keys() != self.entries.keys():
            raise ValueError("missing or duplicate terminal site")
        t = self.table(frame)
        for uid, term in terms.items():
            slots, rows, ids = self.entries[uid]
            if not np.array_equal(slots, term.slots):
                raise ArithmeticError("changed local slot ordering")
            t.E.append(term.energy)
            np.add.at(t.forces, rows, term.forces)
            np.add.at(t.X, ids, term.blocks.reshape(-1, 3, 3))
        return t.finish()


def existing(frame, fc, binding):
    """Make the anchor private. Do not keep a dense caller-owned table alive."""
    if fc.forces is None or "energy_eV" not in fc.metadata:
        raise ValueError("reference needs energy and forces")
    n = frame.n
    raw = fc.B.reshape(len(fc.R), n, 3, n, 3).transpose(0, 1, 3, 2, 4)
    t, i, j = np.nonzero(np.any(raw != 0, axis=(3, 4)))
    part = Partial(
        np.arange(n),
        np.column_stack((i, j, fc.R[t])),
        raw[t, i, j],
        float(fc.metadata["energy_eV"]),
        fc.forces.copy(),
    )
    check = binding.table(frame)
    check.add(part)
    if check.removed or not math.isfinite(part.energy):
        raise ValueError("old calculation incompatible with signed support or energy")
    return check.finish()[0]


def _max(x):
    return float(np.max(np.abs(x), initial=0.0))


def update(before, after, base, old, new, affected, binding):
    """Patch a fixed reference, reindexing only after all old subtractions."""
    if old.keys() != before.index.keys() & affected or new.keys() != after.index.keys() & affected:
        raise ValueError("missing side of terminal replacement")
    if binding.matches(after):
        table = binding.table(after, base)
        _insert(table, before, old, -1)
        _insert(table, after, new)
        return table.finish()
    left = binding.table(before, base)
    _insert(left, before, old, -1)
    remainder, _ = left.finish()

    # Deletion can remove the very row on which a cancellation must be checked.
    to_new = np.asarray([after.index.get(u, -1) for u in before.ids])
    labels = remainder.plan.labels.arcs.copy()
    labels[:, :2] = to_new[labels[:, :2]]
    keep = np.all(labels[:, :2] >= 0, axis=1)
    df = _max(remainder.forces[to_new < 0])
    dh = _max(remainder.X[~keep])
    if not df < 1.0e-8 or not dh < 1.0e-8:
        raise ArithmeticError("uncancelled derivative at a deleted atom")
    retained = to_new >= 0
    carry = Partial(
        to_new[retained],
        labels[keep],
        remainder.X[keep],
        remainder.energy,
        remainder.forces[retained],
    )

    right = Table(after)
    _insert(right, after, new)
    right.add(carry)
    result, audit = right.finish()  # checks removed labels before discarding
    audit.update(deleted_force=df, deleted_ifc=dh, deleted_labels=int((~keep).sum()))
    return result, audit


def export(field, metadata):
    """The standard v1 dense output, with the same zero-slab rule as 03."""
    R, B = field.plan.labels.dense(field.X)
    keep = np.any(B != 0, axis=(1, 2))
    keep |= keep[::-1] | np.all(R == 0, axis=1)
    return IFCs(
        snapshot(field.crystal),
        R[keep],
        B[keep],
        dict(metadata, energy_eV=field.energy),
        field.forces,
    )
