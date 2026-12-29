"""Run with the chgnet extra. Use the local CHGNet 0.3.0 model on CPU."""

from importlib.metadata import distribution
from pathlib import Path

from ase.build import bulk
from chgnet.model.dynamics import CHGNetCalculator

import mosaic
from mosaic.ase_bridge import backend_from_calculator


def main():
    output = Path("ase-si.ifc.npz")
    if output.exists():
        raise SystemExit(f"{output} already exists. Choose a clean directory.")

    # Example ASE session. Skip this setup if your atoms already have a calculator.
    path = distribution("chgnet").locate_file(
        "chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
    )
    expected = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"
    if mosaic.identify(path)["sha256"] != expected:
        raise SystemExit("Expected the bundled CHGNet 0.3.0 weights.")
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.calc = CHGNetCalculator.from_file(str(path), use_device="cpu")

    fc = mosaic.from_ase(atoms)
    fc.save(output)
    print("Saved", output)
    print("X frequencies (THz)", fc.frequencies([0.5, 0, 0.5]).round(4))

    # For a series of structures, convert once and reuse the private backend.
    backend = backend_from_calculator(atoms.calc)
    expanded = atoms.copy()
    expanded.set_cell(1.01 * atoms.cell, scale_atoms=True)
    print(mosaic.execution_summary(mosaic.plan(expanded, backend)))
    other = mosaic.calculate(expanded, backend)
    print("Expanded X frequencies (THz)", other.frequencies([0.5, 0, 0.5]).round(4))


if __name__ == "__main__":
    main()
