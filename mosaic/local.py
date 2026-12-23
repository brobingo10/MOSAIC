"""Public PyTorch receiver interface for small local models."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from ase.neighborlist import neighbor_list

from ._response import image_response
from ._support import Support
from .ifc import Crystal, IFCs


@dataclass
class LocalModel:
    """Adapter for deterministic PyTorch receiver functions with a common cutoff.

    embedding(Z) gives fixed per-site features, shape (n, width). Each step takes
    (central features, neighbor features, neighbor-minus-center bond vectors)
    and returns one site's new vector. The last step returns scalar energy in eV.
    """

    name: str
    cutoff: float
    embedding: Callable
    steps: Sequence[Callable]

    def build(self, crystal: Crystal) -> IFCs:
        if not self.steps or not np.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("supply steps and a positive finite cutoff")
        # ASE returns neighbor j and its shift relative to center i.
        i, j, t, d = neighbor_list("ijSd", crystal.to_ase(), self.cutoff + 1.0e-7)
        if np.any(d < 1.0e-8) or np.any(abs(d - self.cutoff) <= 1.0e-8):
            raise ValueError("coincident sites or ambiguous cutoff")
        keep = d < self.cutoff
        plan = Support(len(crystal), j[keep], i[keep], -t[keep], len(self.steps))
        h = self.embedding(torch.tensor(crystal.numbers)).detach().double()

        def step(k, sites, features, vectors):
            return self.steps[k - 1](features[0], features[1:], vectors)

        meta = {"backend": "mosaic.local", "model": self.name, "cutoff_A": float(self.cutoff)}
        return image_response(crystal, plan, h, step, meta)
