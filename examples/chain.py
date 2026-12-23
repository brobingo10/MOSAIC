"""Two nonlinear receiver layers, fixed illustrative weights, no trained checkpoint."""

import numpy as np
import torch

from mosaic import Crystal, calculate
from mosaic.local import LocalModel


def embedding(z):
    return (z.double() / 10)[:, None]


def update(h, neighbors, r):
    rho = (r * r).sum(dim=1)
    msg = (torch.tanh(neighbors[:, 0] - 0.33 * rho) * torch.exp(-0.4 * rho)).sum()
    return torch.stack((torch.tanh(h[0] + msg), h[0] * msg))


def readout(h, neighbors, r):
    rho = (r * r).sum(dim=1)
    a = (neighbors[:, 0] * torch.exp(-rho) + neighbors[:, 1] * rho).sum()
    return 0.4 * (a - h[0]) ** 2 + torch.sin(h[1] * a)


def chain():
    return Crystal(
        np.diag([2.5, 8, 8]), [[0.0, 0.0, 0.0], [1.15, 0.1, 0.0]], [6, 8], [12.011, 15.999]
    )


def model():
    return LocalModel("two-layer demonstration", 1.7, embedding, [update, readout])


if __name__ == "__main__":
    fc = calculate(chain(), model())
    print(fc.diagnostics())
    print(fc.frequencies([[0.0, 0.0, 0.0], [0.131, 0.0, 0.0], [0.5, 0.0, 0.0]]))
