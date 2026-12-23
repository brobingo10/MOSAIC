"""Run the original solver cross-checks. External 0.1 reference data are optional."""

import argparse
import json
from pathlib import Path

import numpy as np

from mosaic import IFCs, mesh
from mosaic.archive import from_stencil, from_worker20
from mosaic.ifc import THZ
from mosaic.phonopy import fold_to_phonopy

ROOT = Path(__file__).resolve().parents[1]


def peak(x):
    return float(np.abs(x).max())


def archived_responses(archive):
    """Read a separately supplied MOSAIC 0.1 research archive in its original layout."""
    results = archive / "worker20/results"
    report = {}
    for name, source in [
        ("ta2", "002"),
        ("ta3", "003"),
        ("rb", "demo_rb"),
        ("cd", "tiled_cd"),
        ("w", "demo_w"),
        ("la", None),
    ]:
        if name.startswith("ta"):
            fc = from_stencil(archive / f"ta2o5-image-response/derivatives/{source}/stencil.npz")
        elif source:
            fc = from_worker20(results / "runs" / source)
        else:
            fc = IFCs.load(ROOT / "examples/la.ifc.npz")
        with np.load(results / f"direct/fused/{name}.npz", allow_pickle=False) as f:
            matrix = peak(fc.hessian(f["q"]) - f["H"])
            product = peak(fc.hessian(f["generic_q"]) @ f["z"] - f["generic_hz"])
            negative = peak(fc.hessian(-f["generic_q"]) @ f["z"] - f["generic_hz"])
        if max(matrix, product) > 1e-8:
            raise ValueError(f"{name} disagrees with archived FP64 response")
        report[name] = dict(
            backend=fc.metadata["backend"],
            matrix_max_eV_A2=matrix,
            generic_action_max=product,
            reversed_phase_control=negative,
            **fc.diagnostics(),
        )
        del fc
    fc = IFCs.load(ROOT / "examples/la.ifc.npz")
    with np.load(results / "runs/quick_la/minimum.npz", allow_pickle=False) as f:
        np.testing.assert_allclose(fc.dynamical_matrix(f["q"]), f["D"], rtol=0, atol=1.0e-9)
        report["quick_la"] = {
            "q": f["q"].tolist(),
            "lowest_THz": fc.frequencies(f["q"])[0],
            "max_matrix_THz2": peak(fc.dynamical_matrix(f["q"]) - f["D"]),
        }
    return report


def run(archive=None):
    report = {} if archive is None else archived_responses(Path(archive))
    fc = IFCs.load(ROOT / "examples/la.ifc.npz")
    grid = (32, 32, 32)
    fft = fc.mesh_frequencies(grid)
    direct = fc.frequencies(mesh(grid))
    fft_err = peak(fft * abs(fft) - direct * abs(direct))
    if fft_err > 1e-9:
        raise ValueError("Fourier plane and arbitrary-q results disagree")
    report["mesh_la"] = {
        "points": len(fft),
        "min_THz": float(fft.min()),
        "fft_vs_direct_THz2": fft_err,
    }
    ph = fold_to_phonopy(fc, (2, 1, 4))
    waves = np.vstack([mesh([2, 1, 4]), [0.11, 0.13, 0.37]])
    p = ph.run_qpoints(waves, with_dynamical_matrices=True)
    delta = fc.dynamical_matrix(waves, gauge="position") - p.dynamical_matrices * THZ**2
    if peak(delta[:-1]) > 1.0e-9 or peak(delta[-1]) < 1.0e-5:
        raise ValueError("Phonopy export or off-grid control failed")
    report["phonopy_la"] = {
        "repeats": [2, 1, 4],
        "points": len(waves) - 1,
        "commensurate_max_THz2": peak(delta[:-1]),
        "off_grid_q": waves[-1].tolist(),
        "off_grid_max_THz2": peak(delta[-1]),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="optional original 0.1 research data root")
    print(json.dumps(run(parser.parse_args().archive), indent=2, allow_nan=False))
