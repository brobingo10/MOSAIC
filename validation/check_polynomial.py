"""Check automatic MACE product differentiation on generated architectures.

Use the MACE environment. The networks are untrained, small and deterministic.
Each comparison uses the entire native periodic energy at the selected head.
"""

import argparse
import contextlib
import json
import random
import sys

import numpy as np
import torch

from mosaic import calculate, load_backend, validate
from mosaic._trained import default_dtype
from validation.benchmark_compatibility import _compare
from validation.extended_models import structure


def architecture(index):
    # e3nn 0.4.4 stores slices alongside its installed angular constants.
    with torch.serialization.safe_globals([slice]):
        from e3nn import o3
        from mace import modules

    def layer(name):
        return getattr(modules, f"RealAgnostic{name}InteractionBlock")

    rng = random.Random(46)
    for _ in range(index + 1):
        second, first = rng.choices(["Density", "", "DensityResidual", "Residual"], k=2)
    if index >= 24:
        if index % 3 != 1:
            first = "ResidualNonLinear"
        if index % 3 != 2:
            second = "ResidualNonLinear"
    heads = 1 + index % 2
    config = {
        "r_max": 2.35,
        "num_bessel": 5,
        "num_polynomial_cutoff": 5,
        "max_ell": index % 3 + 1,
        "interaction_cls_first": layer(first),
        "interaction_cls": layer(second),
        "num_interactions": index % 3 + 2,
        "num_elements": 2,
        "hidden_irreps": o3.Irreps("6x0e+6x1o"),
        "MLP_irreps": o3.Irreps("4x0e"),
        "atomic_energies": np.array([[0.1, 0.15]] * heads),
        "avg_num_neighbors": 4.0,
        "atomic_numbers": [6, 14],
        "correlation": 2 + index % 2,
        "gate": torch.nn.functional.silu,
        "radial_MLP": [8, 8],
        "heads": [str(j) for j in range(heads)],
        "atomic_inter_shift": [0.03] * heads,
        "atomic_inter_scale": [1.25] * heads,
        "apply_cutoff": index % 4 < 2,
        "use_reduced_cg": bool((index // 2) % 2),
        "use_agnostic_product": index % 7 == 0,
        "use_last_readout_only": index % 4 == 0,
        "pair_repulsion": index % 5 == 0,
    }
    with torch.random.fork_rng(devices=[]), default_dtype(torch.float64):
        torch.random.default_generator.manual_seed(88 + index)
        model = modules.ScaleShiftMACE(**config)
        with torch.no_grad():
            for layer_ in model.interactions:
                if hasattr(layer_, "beta"):
                    # Exercise the learned density, which starts at zero.
                    layer_.beta.fill_(0.6)
    return model, str(heads - 1)


def check(index, device):
    with contextlib.redirect_stdout(sys.stderr):
        model, head = architecture(index)
    crystal = structure("sic")
    options = {"model": model, "head": head, "device": device, "tile": 7}
    backend = load_backend(**options)
    fc = calculate(crystal, backend)
    if fc.metadata["engine"] != "product":
        raise ValueError(f"case {index} missed product dispatch")
    reference = calculate(crystal, engine="grouped", row_batch=4, **options)
    return {
        "case": index,
        "device": device,
        "head": head,
        "sha256": backend.sha256,
        "interactions": fc.metadata["interactions"],
        "correlation": 2 + index % 2,
        "last_readout_only": index % 4 == 0,
        "pair_repulsion": fc.metadata["pair_repulsion"],
        "reduced_cg": bool((index // 2) % 2),
        "agnostic_product": index % 7 == 0,
        "vs_grouped": _compare(reference, fc, portable=False),
        "vs_native": validate(fc, backend)["max_abs"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cases", type=int, nargs="+", default=range(32))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for index in args.cases:
        print(json.dumps(check(index, args.device), allow_nan=False), flush=True)
