"""Independent expression trees as an oracle for directed, signed dependencies."""

from __future__ import annotations

import unittest
from importlib.util import find_spec
from typing import ClassVar

if any(find_spec(name) is None for name in ["torch", "ase"]):
    raise unittest.SkipTest("requires torch, ase")

import numpy as np

from mosaic import Crystal
from mosaic._support import Support
from mosaic.incremental import Frame, affected


class Symbolic:
    """Intern exact expression tuples, including a distinct reverse port for every edge."""

    def __init__(self):
        self.known = {}

    def token(self, expression):
        return self.known.setdefault(expression, len(self.known))

    def evaluate(self, sites, edges, depth):
        inputs = {i: [] for i in sites}
        for sender, receiver, shift in sorted(edges):
            inputs[receiver].append((sender, shift))
        values = [{i: self.token(("attribute", i, data)) for i, data in sites.items()}]
        images = [{i: {(i, 0)} for i in sites}]
        for k in range(1, depth + 1):
            prev, old = values[-1], images[-1]
            updates, labels = {}, {}
            for i, ports in inputs.items():
                terms = tuple((v, t, prev[v]) for v, t in ports)
                updates[i] = self.token(("local", k, prev[i], terms))
                labels[i] = old[i] | {(u, s - t) for v, t in ports for u, s in old[v]}
            values.append(updates)
            images.append(labels)

        # Expand each terminal as a linear objective with unit weight.
        # Transport along all original occurrences before adding the contributions.
        reverse = [None] * depth + [{i: 1 for i in sites}]
        for k in range(depth, 0, -1):
            pieces = {i: [] for i in sites}
            for i, ports in inputs.items():
                worker = (i, values[k][i], reverse[k][i])
                pieces[i].append((*worker, "self", 0))
                for v, t in ports:
                    pieces[v].append((*worker, "sender", t))
            reverse[k - 1] = {i: self.token(("sum", k, *sorted(q))) for i, q in pieces.items()}
        return values, reverse, images


class Graph:
    species: ClassVar = {6: 0, 14: 1}

    def __init__(self, depth):
        self.depth = depth

    def _support(self, c):
        src, dst, x = np.asarray(self.edges, np.int64).T
        shifts = np.zeros((len(x), 3), np.int64)
        shifts[:, 0] = x
        return Support(len(c), src, dst, shifts, self.depth, allow_empty_receivers=True), 0.5


def frame(model, rng, atoms, bonds):
    ids = list(map(int, rng.permutation(sorted(atoms))))
    address = {u: row for row, u in enumerate(ids)}
    edges: ClassVar = [(address[i], address[j], s) for i, j, s in sorted(bonds)]
    rng.shuffle(edges)
    model.edges = edges
    c = Crystal(
        np.eye(3) * 20,
        [[atoms[u][0], 0.0, 0.0] for u in ids],
        [atoms[u][1] for u in ids],
        [28.0] * len(ids),
    )
    return Frame(model, c, ids)


def graph_edges(rng, sites, count):
    def pick():
        return int(rng.choice(sites))

    return {(pick(), pick(), int(rng.choice([-2, -1, 1, 2]))) for _ in range(count)}


class Certificates(unittest.TestCase):
    def test_all_layers_and_occurrences(self):
        rng = np.random.default_rng(140613)
        for trial in range(80):
            model = Graph(1 + trial % 5)
            ids = np.arange(3 + trial % 5, dtype=np.int64) + 2**40
            old = {int(i): (float(k), 6) for k, i in enumerate(ids)}
            new = dict(old)
            edges = graph_edges(rng, ids, 2 * len(ids))
            u, v = int(ids[0]), int(ids[1])
            edges.update({(u, v, -1), (u, v, 2), (u, u, 1)})
            changed = set(edges)
            mode = trial % 8
            if mode in (1, 5):
                new[u] = (np.nextafter(0.0, 1.0), 6)
            if mode in (2, 6):
                new[v] = (1.0, 14)
            if mode == 3:
                changed.remove((u, v, -1))
                changed.add((u, v, 3))
            if mode in (4, 5, 6):
                if mode != 6:
                    del new[int(ids[-1])]
                if mode != 5:
                    new[2**43] = (10.0, 14)
                changed = {(i, j, t) for i, j, t in changed if i in new and j in new}
                changed |= graph_edges(rng, list(new), 3)
            if mode == 7:
                changed = {(u, u, 1)}
            before = frame(model, rng, old, edges)
            after = frame(model, rng, new, changed)
            impact = affected(before, after)
            oracle = Symbolic()
            a, b, left = oracle.evaluate(old, edges, model.depth)
            x, y, right = oracle.evaluate(new, changed, model.depth)
            self.assertEqual(impact.inserted_edges, len(changed - edges))
            self.assertEqual(impact.deleted_edges, len(edges - changed))
            if mode == 0:
                self.assertFalse(any((*impact.forward, *impact.reverse)))
            for layer in range(model.depth + 1):
                for i in set(old) | set(new):
                    if a[layer].get(i) != x[layer].get(i):
                        self.assertIn(i, impact.forward[layer], (trial, layer, i))
                    if b[layer].get(i) != y[layer].get(i):
                        self.assertIn(i, impact.reverse[layer], (trial, layer, i))
                for f, ref in [(before, left), (after, right)]:
                    for i in f.ids:
                        slots = set(map(tuple, f.slots(i, layer).tolist()))
                        self.assertEqual(slots, {(u, d, 0, 0) for u, d in ref[layer][i]})


if __name__ == "__main__":
    unittest.main()
