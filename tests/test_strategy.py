"""Policy boundaries that should not require a checkpoint or accelerator."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class Selection(unittest.TestCase):
    def setUp(self):
        import torch

        from mosaic._support import Support
        from mosaic._trained import TrainedBackend

        # Two independent chains. Each site has two periodic self-images.
        ids = np.repeat([0, 1], 2)
        shifts = np.array([[1, 0, 0], [-1, 0, 0]] * 2)
        self.support = Support(2, ids, ids, shifts, 2)
        self.backend = TrainedBackend(None, device="cpu", tile=1)
        self.backend.depth = 2
        self.backend.cutoff = 1.5
        self.backend.species = {1: 0}
        self.backend.affine = True
        self.backend._prepare(torch.nn.Linear(1, 1))

    def test_graph_rows_and_reuse(self):
        import torch

        from mosaic._graph import Neighborhood
        from mosaic._strategy import select

        for device, rows in (("cpu", "vmap"), ("cuda", "copies")):
            with self.subTest(device=device):
                self.backend.device = torch.device(device)
                with patch("mosaic._strategy.Neighborhood", wraps=Neighborhood) as build:
                    choice = select(self.backend, self.support)
                build.assert_called_once()
                self.assertEqual(choice.engine, "graph")
                self.assertEqual(choice.batch, 1)
                self.assertEqual(choice.metadata()["row_engine"], rows)
                self.assertEqual(choice.details["graph_nodes"], len(choice.graph.atoms))

    def test_only_planning_limits_fall_back(self):
        from mosaic._graph import GraphLimit
        from mosaic._strategy import select

        with patch("mosaic._strategy.Neighborhood", side_effect=GraphLimit):
            self.assertEqual(select(self.backend, self.support).engine, "edge")
            self.backend.affine = False
            grouped = select(self.backend, self.support)
            self.assertEqual(grouped.engine, "grouped")
            self.assertEqual(grouped.details["receiver_group"], 2)
            self.backend.engine = "graph"
            with self.assertRaises(GraphLimit):
                select(self.backend, self.support)
        self.backend.engine = "auto"
        with (
            patch("mosaic._strategy.Neighborhood", side_effect=ArithmeticError),
            self.assertRaises(ArithmeticError),
        ):
            select(self.backend, self.support)

    def test_instrumentation_disables_specialized_tapes(self):
        from mosaic._strategy import select

        self.backend.field_program = "schnet"
        self.backend.model.register_forward_hook(lambda *_: None)
        self.assertEqual(select(self.backend, self.support).engine, "projected")
        for engine in ("edge", "fields"):
            self.backend.engine = engine
            with self.assertRaisesRegex(ValueError, "unmodified model"):
                select(self.backend, self.support)
