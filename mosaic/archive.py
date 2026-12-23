"""Import the supplied periodic image data. Neither path calls a potential."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .ifc import Crystal, IFCs


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def from_worker20(directory):
    """Worker 20 full runs split geometry, IFCs and method between different files."""
    root = Path(directory)
    receipt = json.loads((root / "receipt.json").read_text())
    for name in ("ifc.npz", "minimum.npz", "observation.json"):
        if name not in receipt["files"] or _sha(root / name) != receipt["files"][name]:
            raise ValueError(f"absent or changed Worker 20 artifact {name}")
    obs = json.loads((root / "observation.json").read_text())
    with np.load(root / "minimum.npz", allow_pickle=False) as f:
        c = Crystal(f["cell"], f["x"], f["z"], f["mass"])
        forces = f.get("forces")
    with np.load(root / "ifc.npz", allow_pickle=False) as z:
        return IFCs(
            c,
            z["R"],
            z["B"],
            {
                "backend": "worker20",
                "method": obs["method"],
                "checkpoint": receipt["checkpoint"],
                "ifc_sha256": receipt["files"]["ifc.npz"],
            },
            forces,
        )


def from_stencil(filename):
    """Unpack the supplied Worker 19 Ta2O5 compact Cartesian IFC archive."""
    with np.load(filename, allow_pickle=False) as f:
        c = Crystal(f["lattice"], f["x"], f["z"], f["mass"])
        n = len(c)
        labels = f["labels"]
        if labels.dtype.kind != "i" or labels.ndim != 2 or labels.shape[1] != 4:
            raise ValueError("expected signed integer (atom, Tx, Ty, Tz) labels")
        j = labels[:, 0]
        if np.any((j < 0) | (j >= n)) or len(np.unique(labels, axis=0)) != len(labels):
            raise ValueError("invalid or duplicate stencil label")
        r, t = np.unique(labels[:, 1:], axis=0, return_inverse=True)
        values = f["compact"]
        if values.shape != (n, len(j), 3, 3) or values.dtype != np.float64:
            raise ValueError("expected FP64 Cartesian compact blocks")
        b = np.zeros((len(r), n, 3, n, 3))
        b[t.ravel(), :, :, j, :] = values.transpose(1, 0, 2, 3)
        return IFCs(
            c,
            r,
            b.reshape(-1, 3 * n, 3 * n),
            {"backend": "worker19-stencil", "stencil_sha256": _sha(Path(filename))},
            f["f"],
        )
