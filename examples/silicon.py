"""Build silicon force constants with the trained CHGNet fit from the chgnet extra."""

from importlib.metadata import distribution
from pathlib import Path

from ase.build import bulk

import mosaic


def main():
    output = Path("si.ifc.npz")
    if output.exists():
        raise SystemExit(f"{output} already exists. Run in a new directory or move the file first.")

    checkpoint = distribution("chgnet").locate_file(
        "chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
    )
    # From the MOSAIC catalog. The loader verifies its private copy before loading.
    expected = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"
    model = mosaic.load_backend(checkpoint, sha256=expected)
    atoms = bulk("Si", "diamond", a=5.43)
    print("Plan", mosaic.execution_summary(mosaic.plan(atoms, model)))
    fc = mosaic.calculate(atoms, model)
    print("Build", mosaic.execution_summary(fc))
    print(fc.diagnostics())
    fc.save(output)
    print("Saved", output)
    print("X frequencies (THz)", fc.frequencies([0.5, 0.0, 0.5]).round(4))


if __name__ == "__main__":
    main()
