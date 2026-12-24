"""One-hop PyTorch modules with a shared hidden layer and a local readout.

This small deterministic network has no physical calibration. Run with
python -m examples.receiver_energy example.pt in the graph environment.
"""

import argparse

import torch
from torch import Tensor, nn

from mosaic.graph import receiver_model, save_graph


class Step(nn.Module):
    def __init__(self, final=False):
        super().__init__()
        self.final = final
        self.self_connection = nn.Linear(5, 5)

    def pre(
        self, types: Tensor, h: Tensor, edges: Tensor, r: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        i, j = edges[0], edges[1]
        window = (1 - r.square().sum(1, keepdim=True) / 2.65**2) ** 3
        messages = window * (h[j] + 0.2)
        z = self.self_connection(h) + 0.1 * types[:, None]
        z = z.index_add(0, i, messages)
        pair: Tensor | None = None
        if self.final:
            pair = h.new_zeros((len(h), 1)).index_add(0, i, 0.05 * window.square())
        return z, pair

    def finish(self, types: Tensor, z: Tensor, old: Tensor) -> Tensor:
        h = torch.tanh(z) + 0.2 * old
        return h.square().sum(1, keepdim=True) if self.final else h

    def forward(self, types: Tensor, h: Tensor, edges: Tensor, r: Tensor, count: int) -> Tensor:
        z, pair = self.pre(types, h, edges, r)
        output = self.finish(types[:count], z[:count], h[:count])
        return output if pair is None else output + pair[:count]


class FastStep(Step):
    """Optional action of the preactivation on sender feature tangents."""

    @torch.jit.export
    def mosaic_tangent(
        self, types: Tensor, t: Tensor, edges: Tensor, r: Tensor
    ) -> tuple[Tensor, Tensor]:
        window = (1 - r.square().sum(1, keepdim=True) / 2.65**2) ** 3
        # Species, bias and geometry are fixed during this partial derivative.
        local = torch.nn.functional.linear(t, self.self_connection.weight)
        return local, window[:, None] * t[edges[1]]


def example():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        layer = FastStep()
        return receiver_model(
            nn.Embedding(2, 5),
            [layer, layer, FastStep(final=True)],
            atomic_numbers=[14, 6],
            cutoff_A=2.65,
            pair_cutoffs=[(14, 6, 2.05)],
            name="Recurrent receiver example",
            affine_messages=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    print(save_graph(example(), parser.parse_args().output))
