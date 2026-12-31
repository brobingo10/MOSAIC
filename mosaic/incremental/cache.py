"""Opt-in cache compatible with mosaic.calculate, for a single owner and frozen model."""

from __future__ import annotations

from contextlib import nullcontext
from functools import wraps
from time import perf_counter

import numpy as np
import torch

from mosaic import IFCs
from mosaic._trained import default_dtype

from . import guard, masked, omat, receiver, terms
from .changes import Frame, Unsupported, affected, crystal, identities


def _device(backend):
    """Keep all kernels and scratch on the restored model's CUDA context."""
    dev = getattr(backend, "device", None)
    if isinstance(dev, torch.device) and dev.type == "cuda" and dev.index is not None:
        return torch.cuda.device(dev)
    return nullcontext()


def _with_backend(method):
    @wraps(method)
    def call(owner, backend, *args, **kwargs):
        with _device(backend):
            return method(owner, backend, *args, **kwargs)

    return call


def _with_model(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with _device(self.backend):
            return method(self, *args, **kwargs)

    return call


def _engine(frame, roots, bank):
    if frame.model.name == "mace" and frame.model.device.type == "cpu":
        return omat.calculate(frame, roots, bank)
    return receiver.calculate(frame, roots, bank)


class IFCCache:
    """An immutable anchor by default, or a rolling partition with rolling=True.

    First call builds a complete partition. A pre-existing exact release table
    can instead be attached with from_ifcs, which populates old terms lazily.
    Use stable ids with calculate() when inserting, deleting or reordering atoms.
    Instantiate immediately after backend restoration. Never mutate the backend.
    """

    @_with_backend
    def __init__(
        self, backend, *, rolling=False, max_fraction=0.5, budget_bytes=512 * 2**20, strict=False
    ):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError("invalid derivative budget")
        if (
            not isinstance(max_fraction, (int, float, np.integer, np.floating))
            or isinstance(max_fraction, bool)
            or not 0 < max_fraction <= 1
        ):
            raise ValueError("max_fraction must be in (0, 1]")
        if not isinstance(rolling, bool) or not isinstance(strict, bool):
            raise TypeError("rolling and strict must be booleans")
        self.backend = backend
        self.rolling = rolling
        self.max_fraction = max_fraction
        self.budget_bytes = budget_bytes
        self.strict = strict
        self._frame = None
        self._weights = None
        self._base = None
        self._binding = None
        self._aggregate = False
        self._lazy = False
        self._group = None
        self._bank = {}
        self._roots = {}
        self._unavailable = None
        self.last = {}
        try:
            self._token = guard.bind(backend)
        except Unsupported as e:
            if strict:
                raise
            self._unavailable = str(e)
        else:
            self._meta = guard.description(backend)

    @classmethod
    @_with_backend
    def from_ifcs(cls, backend, table, *, ids=None, trusted=False, aggregate=False, **options):
        """Use an existing full result as fixed anchor.

        trusted=True asserts that this is the exact, unedited result of
        mosaic.calculate with this freshly restored backend. Otherwise rebuild
        once, check the submitted result against it and keep only the newly
        built data. Both routes verify provenance and make a private copy.
        Unsupported adapters use full builds.

        aggregate=True groups dirty roots into one scalar problem per
        endpoint. Only the most recent old root set is retained.
        """
        if not isinstance(table, IFCs):
            raise TypeError("expected mosaic.IFCs")
        if not isinstance(trusted, bool) or not isinstance(aggregate, bool):
            raise TypeError("trusted and aggregate must be booleans")
        obj = cls(backend, **options)
        obj._aggregate = aggregate
        obj._lazy = not aggregate
        if obj.rolling:
            raise ValueError("a table without a full partition needs a fixed anchor")
        start = perf_counter()
        try:
            frame, bounds = obj._prepare(table.crystal, ids)
        except Unsupported as e:
            if obj.strict:
                raise
            obj._unavailable = str(e)
            obj.last = {"mode": "unavailable", "reason": str(e)}
            return obj
        guard.check_reference(backend, table, obj._meta, trusted=trusted)
        checks = None
        if not trusted:
            fresh = backend._baseline_build(table.crystal)
            guard.check_reference(backend, fresh, obj._meta)
            checks = guard.compare_reference(table, fresh)
            table = fresh
        obj._binding = terms.Binding(frame)
        obj._base = terms.existing(frame, table, obj._binding)
        obj._frame = frame
        obj._weights = frame.digest
        guard.ensure_current(backend, obj._token)
        obj.last = dict(
            mode="attached",
            trusted=trusted,
            aggregate=aggregate,
            verification=checks,
            elapsed_s=perf_counter() - start,
            **bounds,
            **obj.storage(),
        )
        return obj

    def storage(self):
        """Numerical payload, excluding graph, Python containers, model and output."""
        jet = sum(x.bytes for x in self._bank.values())
        roots = sum(x.bytes for x in self._roots.values())
        group = 0 if self._group is None else self._group.bytes
        p = self._base
        table = 0 if p is None else sum(a.nbytes for a in (p.rows, p.X, p.forces)) + 8
        indexes = 0 if self._binding is None else self._binding.bytes
        return {
            "first_count": len(self._bank),
            "root_count": len(self._roots),
            "jet_bytes": jet,
            "root_bytes": roots,
            "base_bytes": table,
            "index_bytes": indexes,
            "group_bytes": group,
            "payload_bytes": jet + roots + table + indexes + group,
        }

    def _prepare(self, c, ids):
        if self._unavailable:
            raise Unsupported(self._unavailable)
        guard.ensure_current(self.backend, self._token)
        ref = self._frame
        if ref is not None:
            if not np.array_equal(ref.crystal.cell, c.cell):
                raise Unsupported("changed lattice")
            if ids is None:
                if len(c) != ref.n:
                    raise Unsupported("supply stable ids for insertion or deletion")
                ids = ref.ids
        frame = Frame(self.backend, c, ids)
        bounds = guard.check_frame(frame, self.budget_bytes, self._aggregate, self._lazy)
        t = perf_counter()
        frame.digest = guard.weight_digest(self.backend)
        bounds["weight_check_s"] = perf_counter() - t
        if ref is not None and self._weights != frame.digest:
            raise Unsupported("model tensor contents changed since cache construction")
        return frame, bounds

    @_with_model
    def inspect(self, atoms, *, ids=None):
        """Report conservative layer invalidation without computing derivatives."""
        if self._frame is None:
            raise ValueError("no anchor calculation")
        frame, _ = self._prepare(crystal(atoms), ids)
        return affected(self._frame, frame)

    def _impact(self, frame, info):
        old = self._frame
        if old is None:
            return None, None
        edit = affected(old, frame)
        info.update(edit.stats())
        counts = [len(edit.roots & f.index.keys()) for f in (old, frame)]
        fraction = max(counts[0] / old.n, counts[1] / frame.n)
        info.update(affected_old=counts[0], affected_new=counts[1], affected_fraction=fraction)
        if fraction > self.max_fraction:
            raise Unsupported("large affected fraction")
        keep = None
        if self._lazy:
            keep = guard.active_budget(
                old, frame, edit, self._roots, self._bank, self.budget_bytes, info
            )
        return edit, keep

    @_with_model
    def plan(self, atoms, *, ids=None):
        """Support and required derivative counts, with no mutation or differentiation.

        This implements mosaic.plan(atoms, cache). A following build checks
        the current input and backend again. The counts are conservative
        structural work, not predictions of speed or peak process memory.
        """
        c = crystal(atoms)
        if ids is not None:
            ids = identities(len(c), ids)
        info = {}
        try:
            frame, limits = self._prepare(c, ids)
            edit, _ = self._impact(frame, info)
        except Unsupported as reason:
            if self.strict:
                raise
            other = getattr(self.backend, "plan", None)
            full = other(c) if callable(other) else {"n": len(c), "engine": "full"}
            return dict(full, reuse=dict(info, mode="fallback", reason=str(reason)))

        old = self._frame
        dirty = set(frame.ids) if edit is None else edit.roots
        fresh = frame.index.keys() & dirty
        before = set() if self._base is None else old.index.keys() & dirty
        if self._aggregate:
            known = self._group is not None and self._group.roots == before
            required = set() if known else before
            mode = "aggregate"
        elif self._base is not None:
            required = before - self._roots.keys()
            mode = "patch"
        else:
            required = set()
            mode = "prime" if old is None else "partition"
        info.update(
            mode=mode,
            old_roots=len(required),
            new_roots=len(fresh),
            old_roots_reused=len(before) - len(required),
            unchanged_roots=frame.n - len(fresh),
            reuse_addresses=self._binding is not None and self._binding.matches(frame),
        )
        if self._aggregate:
            for tag, source, roots in (("old", old, required), ("new", frame, fresh)):
                sites = set(roots)
                for _ in range(source.depth):
                    sites = source.predecessors(sites)
                info[tag + "_sites"] = len(sites)
        elif self.backend.name == "mace" and self.backend.device.type == "cpu":
            previous = set() if old is None else old.predecessors(required)
            need = previous - self._bank.keys()
            invalid = set(frame.ids) if edit is None else edit.forward[1]
            valid = (self._bank.keys() | need) - invalid
            inputs = frame.predecessors(fresh)
            info.update(
                old_first_new=len(need),
                old_first_reused=len(previous) - len(need),
                new_first_new=len(inputs - valid),
                new_first_reused=len(inputs & valid),
            )
        return dict(
            frame.plan.cost(),
            engine="incremental-" + self.backend.name,
            cutoff_gap_A_capped=frame.gap,
            reuse=info,
            derivative_bound_bytes=limits["jets_bound"] + limits["roots_bound"],
            retained=self.storage(),
        )

    def build(self, crystal):
        """MOSAIC backend protocol for fixed input ordering."""
        return self.calculate(crystal)

    @_with_model
    def calculate(self, atoms, *, ids=None):
        """Return a complete IFCs. Numerical failures propagate without changing the cache."""
        start = perf_counter()
        self.last = {"mode": "failed"}
        c = crystal(atoms)
        if ids is not None:
            ids = identities(len(c), ids)
        old = self._frame
        info = {}
        try:
            frame, bounds = self._prepare(c, ids)
            info.update(bounds)
            edit, keep = self._impact(frame, info)
        except Unsupported as reason:
            if self.strict:
                self.last = dict(info, mode="ineligible", reason=str(reason))
                raise
            result = self.backend.build(c)
            self.last = dict(
                info,
                mode="fallback",
                reason=str(reason),
                elapsed_s=perf_counter() - start,
                **self.storage(),
            )
            return result

        # No catch or retry past preflight. All changes until export are private.
        t0 = perf_counter()
        dirty = set(frame.ids) if edit is None else edit.roots
        invalid = set(frame.ids) if edit is None else edit.forward[1]
        old_bank, old_terms = self._bank.copy(), self._roots.copy()
        if keep is not None:
            roots, centers = keep
            old_bank = {k: v for k, v in old_bank.items() if k in centers}
            old_terms = {k: v for k, v in old_terms.items() if k in roots}
        fresh = frame.index.keys() & dirty
        with default_dtype(torch.float64):
            if self._aggregate:
                need = old.index.keys() & dirty
                before = self._group
                if before is not None and before.roots == need:
                    info["old"] = {"roots": 0, "reused": len(need)}
                else:
                    before, info["old"] = masked.calculate(old, need)
                updated, info["new"] = masked.calculate(frame, fresh)
            else:
                if self._base is not None:
                    need = (old.index.keys() & dirty) - old_terms.keys()
                    extra, info["old"] = _engine(old, need, old_bank)
                    old_terms.update(extra)
                    before = {k: old_terms[k] for k in old.ids if k in dirty}
                bank = {k: v for k, v in old_bank.items() if k not in invalid and k in frame.index}
                updated, info["new"] = _engine(frame, fresh, bank)
        t1 = perf_counter()
        binding = self._binding
        info["reuse_addresses"] = binding is not None and binding.matches(frame)
        if self._base is None:
            selected = {k: updated[k] if k in fresh else old_terms[k] for k in frame.ids}
            if not info["reuse_addresses"]:
                binding = terms.Binding(frame, selected)
            field, audit = binding.assemble(frame, selected)
            mode = "prime" if old is None else "partition"
        else:
            field, audit = terms.update(old, frame, self._base, before, updated, dirty, binding)
            mode = "aggregate" if self._aggregate else "patch"
        t2 = perf_counter()
        meta = dict(
            self._meta,
            engine="incremental-" + frame.model.name,
            derivative="complete signed site-energy partition",
            cutoff_gap_A_capped=frame.gap,
            plan=frame.plan.cost(),
            reuse={"mode": mode, "roots": len(fresh), "layers": info.get("dirty_forward")},
        )
        result = terms.export(field, meta)
        if result.asr >= 1.0e-8 or result.reciprocity >= 1.0e-8:
            raise ArithmeticError("incremental raw residual exceeds gate")
        if self._lazy and "working" in info:
            retained = sum(v.bytes for v in old_terms.values()) + sum(
                v.bytes for v in old_bank.values()
            )
            active = sum(v.bytes for v in updated.values())
            if bank:
                active += sum(bank[u].bytes for u in frame.predecessors(fresh))
            if retained > self.budget_bytes or active != info["working"]["new_bytes"]:
                raise ArithmeticError("derivative byte forecast violated")
        guard.ensure_current(self.backend, self._token)
        if self._aggregate:
            if before.roots:
                self._group = before
        elif self._base is not None:
            self._bank, self._roots = old_bank, old_terms
        elif old is None or self.rolling:
            self._frame, self._roots, self._bank = frame, selected, bank
            self._weights = frame.digest
            self._binding = binding
        end = perf_counter()
        self.last = dict(
            info,
            mode=mode,
            audit=audit,
            planning_s=t0 - start,
            derivatives_s=t1 - t0,
            assembly_s=t2 - t1,
            export_s=end - t2,
            elapsed_s=end - start,
            **self.storage(),
        )
        return result
