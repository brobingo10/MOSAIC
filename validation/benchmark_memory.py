"""One construction path per interpreter for independent CPU RSS measurements."""

import argparse
import json
import resource
from pathlib import Path

import mosaic
from validation.benchmark_release import measure, old_package
from validation.check_models import geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("backend", choices=["mace", "nequip", "sevennet"])
    parser.add_argument("engine", choices=["reference", "batch"])
    args = parser.parse_args()
    old = old_package(args.reference)
    package = old if args.engine == "reference" else mosaic
    opts = {} if package is old else {"row_batch": 16}
    atoms = geometry(args.backend, "la")[0]
    net = package.load_backend(args.backend, tile=64, **opts)
    for trial in ("cold_build", "warm_build"):
        fc, data = measure(lambda: package.calculate(atoms, net))
        print(
            json.dumps(
                {
                    "trial": trial,
                    "package": package.__version__,
                    "backend": args.backend,
                    "sha256": net.sha256,
                    "engine": args.engine,
                    "blocks": sum(1 for _ in fc.iter_blocks()),
                    "energy_eV": fc.metadata["energy_eV"],
                    "process_peak_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    **data,
                },
                allow_nan=False,
            ),
            flush=True,
        )
        del fc


if __name__ == "__main__":
    main()
