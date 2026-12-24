"""Small, untrained two-hop site energy illustrating the MOSAIC graph contract.

Run `python examples/graph_energy.py example.pt` in the graph environment.
This example tests integration and has no physical calibration.
"""

import argparse
from pathlib import Path

import torch


class SiteEnergy(torch.nn.Module):
    mosaic_spec = {  # noqa: RUF012 - TorchScript cannot parse ClassVar
        "format": "mosaic.graph/1",
        "name": "Two-hop example",
        "atomic_numbers": [6, 14],
        "cutoff_A": 2.65,
        "layers": 2,
        "energy_unit": "eV",
        "length_unit": "angstrom",
    }

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.7, dtype=torch.float64))

    def forward(
        self, numbers: torch.Tensor, edge_index: torch.Tensor, vectors: torch.Tensor
    ) -> torch.Tensor:
        center, neighbor = edge_index[0], edge_index[1]
        squared_length = vectors.square().sum(dim=1)
        radial = (1 - squared_length / (2.65**2)) ** 3
        h = numbers.double() / 14
        for _ in range(2):
            messages = h[neighbor] * radial
            total = torch.zeros_like(h).index_add(0, center, messages)
            h = torch.tanh(h + self.scale * total)
        return h.square()

    def mosaic_fields(self, tape):
        """Optional primitive-cell decomposition for the fields engine.

        Each function operates independently on the rows it receives.
        The tape supplies the translated rows and all derivative operations.
        """
        initial = tape.numbers.double()[:, None] / 14
        radial = tape.apply(
            lambda r: (1 - r.square().sum(1, keepdim=True) / 2.65**2) ** 3,
            tape.vectors.rows(),
        )
        first = tape.aggregate(lambda w: w * initial[tape.neighbor], radial.rows())
        h = tape.apply(lambda msg: torch.tanh(initial + self.scale * msg), first.rows())
        second = tape.aggregate(lambda w, x: w * x, radial.rows(), tape.neighbors(h))
        return tape.apply(
            lambda state, msg: torch.tanh(state + self.scale * msg).square(),
            h.rows(),
            second.rows(),
        )


class ScalarEnergy(torch.nn.Module):
    """Expose just a scalar sum or mean from a dictionary output."""

    def __init__(self, mean: bool = False):
        super().__init__()
        self.local = SiteEnergy()
        self.mean = mean
        self.mosaic_spec = dict(
            SiteEnergy.mosaic_spec,
            energy_key="energy",
            energy_output="mean" if mean else "total",
        )

    def forward(
        self, numbers: torch.Tensor, edge_index: torch.Tensor, vectors: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        values = self.local(numbers, edge_index, vectors)
        return {"energy": values.mean() if self.mean else values.sum()}


if __name__ == "__main__":
    from mosaic.graph import save_graph

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    save_graph(SiteEnergy(), parser.parse_args().output)
