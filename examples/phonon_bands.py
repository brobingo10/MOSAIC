"""Run from the checkout with python -m examples.phonon_bands.

Requires graph, bands and plots. This untrained example exercises the
workflow only. Its silicon frequencies have no physical calibration.
"""

from ase.build import bulk

import mosaic
from examples.graph_energy import SiteEnergy
from mosaic.bands import band_structure


def build_silicon():
    atoms = bulk("Si", "diamond", a=5.43)
    backend = mosaic.load_backend(model=SiteEnergy())
    fc = mosaic.calculate(atoms, backend)
    fc.save("toy-si.npz")
    return fc


def main():
    fc = build_silicon()  # Or use mosaic.IFCs.load("toy-si.npz") in a later session.
    bands = band_structure(fc, path="auto")
    print(bands.metadata)
    print(bands.ticks)
    bands.save(csv="toy-si.csv", plot="toy-si.pdf")
    print("Saved toy-si.npz, toy-si.csv and toy-si.pdf")
    print("Mesh shape", fc.mesh_frequencies((12, 12, 12)).shape)


if __name__ == "__main__":
    main()
