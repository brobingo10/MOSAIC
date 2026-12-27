"""Acceptance, rejection and transactional behavior of the opt-in public surface."""

from __future__ import annotations

import os
import unittest
from importlib.util import find_spec

if any(find_spec(name) is None for name in ["torch", "ase"]):
    raise unittest.SkipTest("requires torch, ase")
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms

import mosaic
from mosaic.incremental import IFCCache, Unsupported, terms
from validation.compare_release import check


def chain(n, spacing=3.24):
    rng = np.random.default_rng(14127 + n)
    pos = rng.uniform(-0.077, 0.077, (n, 3)) + [0.2, 6.5, 6.5]
    pos[:, 0] += spacing * np.arange(n)
    z = np.where(np.arange(n) % 5 == 1, 28, 29)
    return Atoms(numbers=z, positions=pos, cell=[n * spacing, 13.0, 13.0], pbc=True)


def matches(a, b):
    check(a, b, extended=True)


class Unknown:
    def build(self, c):
        return mosaic.IFCs(c, [[0, 0, 0]], np.zeros((1, 3, 3)), {"sentinel": True})


class Protocol(unittest.TestCase):
    def test_not_a_qualified_backend(self):
        cache = IFCCache(Unknown())
        a = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[8.0, 8.0, 8.0], pbc=True)
        self.assertTrue(mosaic.calculate(a, cache).metadata["sentinel"])
        self.assertEqual(cache.last["mode"], "fallback")
        self.assertEqual(mosaic.plan(a, cache)["reuse"]["mode"], "fallback")
        with self.assertRaises(Unsupported):
            IFCCache(Unknown(), strict=True)
        with self.assertRaises(ValueError):
            cache.inspect(a)

    def test_bad_options(self):
        for kw in [
            {"budget_bytes": 1.0},
            {"budget_bytes": -1},
            {"max_fraction": 0},
            {"max_fraction": float("nan")},
            {"max_fraction": 1.5},
            {"max_fraction": True},
            {"max_fraction": None},
            {"rolling": "False"},
            {"strict": 1},
        ]:
            with self.assertRaises((TypeError, ValueError)):
                IFCCache(Unknown(), **kw)


@unittest.skipUnless(
    os.environ.get("MODEL_MODE") in ("mace", "sevennet")
    or (os.environ.get("MODEL_MODE") == "nequip" and os.environ.get("NEQUIP_SIZE", "S") == "S"),
    "needs a supported cache model",
)
class Endpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = mosaic.load_backend(os.environ["MODEL_MODE"], engine="auto", acceleration="off")
        cls.a = chain(16)
        cls.b = cls.a.copy()
        cls.b.positions[0] += [0.03, -0.02, 0.05]
        cls.ref = mosaic.calculate(cls.a, cls.net)
        cls.expected = mosaic.calculate(cls.b, cls.net)

    def cache(self, **options):
        return IFCCache.from_ifcs(self.net, self.ref, trusted=True, max_fraction=1.0, **options)

    def test_provenance_is_bound_only_after_selection(self):
        from mosaic._accelerate.eligibility import check as eligible

        net = self.net
        original = IFCCache(net, strict=True)
        with patch.object(net, "sha256", "0" * 64), patch.object(net, "digest_kind", "state_dict"):
            eligible(net)
            other = IFCCache(net, strict=True)
            self.assertEqual(other.plan(self.a)["engine"], "incremental-" + net.name)
            with self.assertRaisesRegex(Unsupported, "configuration changed"):
                original.plan(self.a)
            with self.assertRaisesRegex(ValueError, "metadata mismatch"):
                IFCCache.from_ifcs(net, self.ref, trusted=True, strict=True)

    def test_existing_provenance(self):
        net, ref = self.net, self.ref
        original = IFCCache.from_ifcs(net, ref)
        self.assertEqual(original.last["mode"], "attached")

        # An accepted small discrepancy cannot get into the private field.
        changed = dict(ref.metadata, energy_eV=ref.metadata["energy_eV"] + 1.0e-10)
        small = mosaic.IFCs(ref.crystal, ref.R, ref.B, changed, ref.forces)
        audited = IFCCache.from_ifcs(net, small)
        self.assertGreater(abs(audited._base.energy - changed["energy_eV"]), 5.0e-11)
        with self.assertRaises(ValueError):
            self.cache(rolling=True)
        with self.assertRaises(TypeError):
            self.cache(aggregate=1)
        with self.assertRaises(TypeError):
            IFCCache.from_ifcs(net, None)
        altered = mosaic.IFCs(ref.crystal, ref.R, ref.B * 1.001, ref.metadata, ref.forces)
        with self.assertRaisesRegex(ValueError, "fresh"):
            IFCCache.from_ifcs(net, altered)
        altered.metadata["sha256"] = "missing"
        with self.assertRaisesRegex(ValueError, "metadata mismatch"):
            IFCCache.from_ifcs(net, altered, trusted=True)
        incomplete = mosaic.IFCs(ref.crystal, ref.R, ref.B, ref.metadata)
        with self.assertRaisesRegex(ValueError, "forces"):
            IFCCache.from_ifcs(net, incomplete, trusted=True)

    def test_fallback(self):
        tiny = IFCCache(self.net, budget_bytes=1)
        matches(tiny.calculate(self.a), self.ref)
        self.assertEqual(tiny.last["mode"], "fallback")
        self.assertIn("budget", tiny.last["reason"])
        self.assertEqual(tiny.storage()["payload_bytes"], 0)
        cache = IFCCache.from_ifcs(self.net, self.ref, trusted=True, max_fraction=0.01)
        original = cache._frame
        for a, reason in [(self.b, "fraction"), (self.a[1:], "stable ids")]:
            matches(cache.calculate(a), mosaic.calculate(a, self.net))
            self.assertIn(reason, cache.last["reason"])
        strained = self.a.copy()
        strained.set_cell(self.a.cell.array * 1.003, scale_atoms=True)
        matches(cache.calculate(strained), mosaic.calculate(strained, self.net))
        self.assertIn("lattice", cache.last["reason"])
        self.assertIs(cache._frame, original)
        matches(cache.calculate(self.a), self.ref)
        self.assertEqual(cache.last["mode"], "patch")

    def test_default_guard(self):
        cache = IFCCache.from_ifcs(self.net, self.ref, trusted=True)
        variant = self.b.copy()
        variant.numbers[8] = 30
        expected = mosaic.plan(variant, cache)["reuse"]
        self.assertEqual(expected["mode"], "fallback")
        self.assertGreater(expected["affected_fraction"], 0.5)
        matches(cache.calculate(variant), mosaic.calculate(variant, self.net))
        self.assertEqual(cache.last["mode"], "fallback")
        self.assertEqual(expected["affected_new"], cache.last["affected_new"])
        self.assertEqual(cache.storage()["root_count"], 0)
        matches(cache.calculate(self.a), self.ref)
        self.assertEqual(cache.last["affected_fraction"], 0.0)

    def test_input_guard(self):
        cache = self.cache(strict=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            cache.calculate(self.a, ids=[0] * len(self.a))
        a = self.a.copy()
        a.pbc = False
        with self.assertRaisesRegex(ValueError, "periodicity"):
            cache.calculate(a)
        b = Atoms(
            "Cu2",
            positions=[[0.0, 0.0, 0.0], [self.net.cutoff, 0.0, 0.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=True,
        )
        with self.assertRaisesRegex(ValueError, "cutoff"):
            IFCCache(self.net).calculate(b)
        with torch.inference_mode(), self.assertRaises(Unsupported):
            cache.calculate(self.a)

    def test_limited_attachment(self):
        limit = {"mace": 850000, "nequip": 13000, "sevennet": 110000}[self.net.name]
        cache = self.cache(strict=True, budget_bytes=limit)
        self.assertGreater(cache.last["jets_bound"] + cache.last["roots_bound"], limit)
        near = cache.calculate(self.b)
        matches(near, self.expected)
        c = self.a.copy()
        c.numbers[8] = 30
        prediction = cache.plan(c)["reuse"]["working"]
        self.assertGreater(prediction["dropped_roots"], 0)
        self.assertGreater(prediction["untrimmed_bytes"], limit)
        before = cache.storage()
        with (
            patch.object(terms, "export", side_effect=ArithmeticError("poison")),
            self.assertRaises(ArithmeticError),
        ):
            cache.calculate(c)
        self.assertEqual(before, cache.storage())
        self.assertEqual(cache.plan(self.b)["reuse"]["old_roots"], 0)
        matches(cache.calculate(c), mosaic.calculate(c, self.net))
        self.assertEqual(cache.last["working"], prediction)
        self.assertLessEqual(cache.last["jet_bytes"] + cache.last["root_bytes"], limit)
        self.assertGreater(cache.plan(self.b)["reuse"]["old_roots"], 0)
        tiny = self.cache(budget_bytes=1)
        self.assertEqual(tiny.plan(self.b)["reuse"]["mode"], "fallback")
        matches(tiny.calculate(self.b), self.expected)
        self.assertEqual(tiny.last["mode"], "fallback")
        self.assertEqual(tiny.storage()["root_count"], 0)

    def test_model_guard(self):
        cache = self.cache(strict=True)
        with (
            patch.object(self.net, "tile", max(1, self.net.tile - 1)),
            self.assertRaises(Unsupported),
        ):
            cache.calculate(self.b)
        handle = self.net.model.register_forward_hook(lambda *args: None)
        try:
            with self.assertRaises(Unsupported):
                cache.calculate(self.b)
        finally:
            handle.remove()
        if hasattr(self.net, "blocks") or hasattr(self.net, "layers"):
            name = "blocks" if hasattr(self.net, "blocks") else "layers"
            with (
                patch.object(self.net, name, list(reversed(getattr(self.net, name)))),
                self.assertRaises(Unsupported),
            ):
                cache.calculate(self.b)
        self.assertEqual(cache.inspect(self.b).changes.moved, {0})

    def test_raw_write_without_version_change(self):
        cache = self.cache(strict=True)
        t = next(p for p in self.net.model.parameters() if p.is_floating_point() and p.numel())
        version = t._version
        original = t.detach().clone()
        try:
            t.data.add_(0.125)
            self.assertEqual(t._version, version)
            with self.assertRaisesRegex(Unsupported, "tensor contents"):
                cache.calculate(self.b)
        finally:
            t.data.copy_(original)
        self.assertEqual(cache.inspect(self.b).changes.moved, {0})

    def test_no_old_side_recompute(self):
        for mode in (False, True):
            cache = self.cache(strict=True, aggregate=mode)
            before = cache.storage()
            expected = mosaic.plan(self.b, cache)["reuse"]
            self.assertEqual(cache.storage(), before)
            first = cache.calculate(self.b)
            matches(first, self.expected)
            for side in ("old", "new"):
                self.assertEqual(cache.last[side]["roots"], expected[side + "_roots"])
                if "first_new" in cache.last[side]:
                    self.assertEqual(cache.last[side]["first_new"], expected[side + "_first_new"])
                    self.assertEqual(
                        cache.last[side]["first_reused"], expected[side + "_first_reused"]
                    )
            self.assertGreater(cache.last["old"]["roots"], 0)
            new = self.a.copy()
            new.numbers[0] = 30
            self.assertEqual(cache.plan(new)["reuse"]["old_roots"], 0)
            matches(cache.calculate(new), mosaic.calculate(new, self.net))
            self.assertEqual(cache.last["old"]["roots"], 0)
            if mode:
                self.assertGreater(cache.last["old"]["reused"], 0)
            self.assertGreater(cache.last["new"]["roots"], 0)

    def test_immutable_attached_input(self):
        a = self.a.copy()
        c = mosaic.Crystal.from_ase(a)
        ref = mosaic.IFCs(c, self.ref.R, self.ref.B, self.ref.metadata, self.ref.forces)
        cache = IFCCache.from_ifcs(self.net, ref, trusted=True)
        for x in (ref.B, c.positions, ref.forces):
            x.flags.writeable = True
            x.flat[0] += 0.125
        ref.metadata["energy_eV"] = -1234.0
        got = cache.calculate(a)
        matches(got, self.ref)
        self.assertFalse(cache.last["new"]["roots"])
        got.crystal.positions.flags.writeable = True
        got.crystal.positions[0, 1] += 5.0
        self.assertFalse(cache.inspect(a).roots)

    def test_positive_partition_and_isotope(self):
        cache = IFCCache(self.net, max_fraction=1.0, strict=True, rolling=True)
        self.assertEqual(mosaic.plan(self.a, cache)["reuse"]["new_roots"], len(self.a))
        matches(mosaic.calculate(self.a, cache), self.ref)
        old = cache._roots.copy()
        one = cache.calculate(self.b)
        matches(one, self.expected)
        for u, term in old.items():
            self.assertEqual(term is cache._roots[u], u not in cache.last["roots"])
        iso = self.b.copy()
        masses = iso.get_masses()
        masses[0] += 3.0
        iso.set_masses(masses)
        two = cache.calculate(iso)
        self.assertEqual(cache.last["new"]["roots"], 0)
        np.testing.assert_array_equal(one.B, two.B)
        self.assertGreater(
            np.max(abs(two.frequencies([0.1, 0.2, 0.3]) - one.frequencies([0.1, 0.2, 0.3]))), 1.0e-5
        )
        self.assertEqual(cache.last["masses"], [0])

    def test_stable_identity_vacancy_reinsertion_and_reordering(self):
        ids = np.arange(len(self.a)) + 98
        seq = np.delete(np.arange(len(ids)), 3)[::-1]
        cache = IFCCache(self.net, rolling=True, strict=True, max_fraction=1.0)
        cache.calculate(self.a, ids=ids)
        vacancy = self.a[seq]
        with self.assertRaises(Unsupported):
            cache.calculate(vacancy)
        matches(cache.calculate(vacancy, ids=ids[seq]), mosaic.calculate(vacancy, self.net))
        matches(cache.calculate(self.a, ids=ids), self.ref)
        swapped = self.a.copy()
        swapped.numbers[0] = 28
        matches(cache.calculate(swapped, ids=ids), mosaic.calculate(swapped, self.net))

    def test_automatic_attachment_boundary(self):
        automatic = mosaic.load_backend(os.environ["MODEL_MODE"], engine="auto")
        fc = mosaic.calculate(self.a, automatic)
        cache = IFCCache.from_ifcs(automatic, fc, strict=True, max_fraction=1)
        self.assertIsNotNone(cache.last["verification"])
        if fc.metadata["engine"] in {"cover", "point", "packed", "joint"}:
            with self.assertRaises(ValueError):
                IFCCache.from_ifcs(automatic, fc, trusted=True)
        matches(mosaic.calculate(self.b, cache), self.expected)

    def test_no_retry_or_partial_commit(self):
        cache = self.cache()
        state = cache.storage()
        with (
            patch.object(self.net, "build", side_effect=AssertionError("unexpected retry")),
            patch.object(terms, "export", side_effect=ArithmeticError("poison")),
            self.assertRaisesRegex(ArithmeticError, "poison"),
        ):
            cache.calculate(self.b)
        self.assertEqual(cache.storage(), state)
        self.assertEqual(cache.last["mode"], "failed")
        matches(cache.calculate(self.b), self.expected)
        rolling = IFCCache(self.net, max_fraction=1.0, rolling=True)
        rolling.calculate(self.a)
        old = rolling._frame
        with (
            patch.object(terms, "export", side_effect=ArithmeticError("poison")),
            self.assertRaises(ArithmeticError),
        ):
            rolling.calculate(self.b)
        self.assertIs(rolling._frame, old)
        self.assertEqual(rolling.inspect(self.b).changes.moved, {0})

    def test_zz_version_counter(self):
        cache = self.cache(strict=True)
        with torch.no_grad():
            next(self.net.model.parameters()).add_(0.0)
        with self.assertRaises(Unsupported):
            cache.calculate(self.b)


if __name__ == "__main__":
    unittest.main()
