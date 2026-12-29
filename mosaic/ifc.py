"""Periodic harmonic force constants in the input cell gauge."""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

FORMAT = "mosaic.ifc/1"
THZ = 15.633302  # sqrt(eV / (amu Å²)) / (2 pi), as in the reference data
Block = tuple[int, int, tuple[int, int, int], np.ndarray]


def _real(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be finite and real")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite and real")
    return a


def _integer(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iu" or np.any(a > 2**31 - 1) or np.any(a < -(2**31)):
        raise ValueError(f"{name} must contain integers within signed 32-bit range")
    return np.asarray(a, dtype=np.int64)


def _fixed(a):
    result = a.copy(order="C")
    result.flags.writeable = False
    return result


@dataclass(frozen=True, eq=False)
class Crystal:
    """ASE row lattice, Cartesian positions in Å, masses in amu. All axes periodic."""

    cell: np.ndarray
    positions: np.ndarray
    numbers: np.ndarray
    masses: np.ndarray

    def __post_init__(self):
        cell = _real(self.cell, "cell")
        pos = _real(self.positions, "positions")
        z = _integer(self.numbers, "numbers")
        m = _real(self.masses, "masses")
        if cell.shape != (3, 3) or np.linalg.matrix_rank(cell) != 3:
            raise ValueError(
                "expected three independent lattice vectors. Supply a full 3D cell in Å."
            )
        if z.ndim != 1 or not z.size or np.any((z < 1) | (z > 118)):
            raise ValueError("expected one atomic number per site")
        if pos.shape != (z.size, 3) or m.shape != z.shape or np.any(m <= 0):
            raise ValueError("expected one position and positive mass per site")
        for key, a in zip(("cell", "positions", "numbers", "masses"), (cell, pos, z, m)):
            object.__setattr__(self, key, _fixed(a))

    def __len__(self):
        return self.numbers.size

    @classmethod
    def from_ase(cls, atoms):
        if not all(atoms.pbc):
            raise ValueError(
                "MOSAIC requires periodicity in all three directions. Check the cell and "
                "PBC flags. For a periodic crystal use extended XYZ with lattice and PBC "
                "or an ASE Atoms with pbc=True."
            )
        return cls(atoms.cell.array, atoms.positions, atoms.numbers, atoms.get_masses())

    def to_ase(self):
        from ase import Atoms

        return Atoms(
            numbers=self.numbers,
            positions=self.positions,
            cell=self.cell,
            masses=self.masses,
            pbc=True,
        )


def _as_crystal(atoms):
    """Use the same single-frame structure contract in the CLI and Python."""
    if isinstance(atoms, Crystal):
        return atoms
    if isinstance(atoms, (str, os.PathLike)):
        source = Path(atoms).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"structure file {source} not found. Check the input path.")
        try:
            from ase.io import read
            from ase.io.formats import UnknownFileTypeError
        except ImportError as exc:
            raise ImportError(
                "Reading a structure requires ASE. Run 'mosaic backends' and install the "
                "extra for your model. For an existing IFC archive use 'mosaic phonons'."
            ) from exc
        try:
            frames = read(source, index=":2")
        except (UnknownFileTypeError, StopIteration, IndexError, ValueError) as exc:
            raise ValueError(
                f"Could not read {source} as a structure. Supply one periodic ASE frame "
                "such as extended XYZ. For an IFC archive use IFCs.load or 'mosaic phonons'."
            ) from exc
        if len(frames) != 1:
            raise ValueError(f"expected one structure in {source}. Export a single periodic frame.")
        atoms = frames[0]
    if not hasattr(atoms, "pbc"):
        raise TypeError("expected an ASE Atoms, mosaic.Crystal or a single-frame structure path")
    return Crystal.from_ase(atoms)


def _points(q):
    q = _real(q, "fractional wave vectors")
    if not q.size or q.shape[-1:] != (3,):
        raise ValueError("expected fractional q with shape (..., 3), for example [0, 0.5, 0]")
    return q


def _mesh_shape(shape):
    d = _integer(shape, "mesh")
    if d.shape != (3,) or np.any(d < 1):
        raise ValueError("mesh needs three positive integers, for example (8, 8, 8)")
    return tuple(map(int, d))


def mesh(shape):
    """Gamma-centered fractional mesh in C order, last coordinate fastest."""
    d = _mesh_shape(shape)
    return np.indices(d, dtype=float).reshape(3, -1).T / d


def path(vertices, intervals):
    """Interpolate each segment in the specified reciprocal basis, keeping both ends."""
    points = _points(vertices)
    if points.ndim != 2 or len(points) < 2 or type(intervals) is not int or intervals < 1:
        raise ValueError(
            "need at least two vertices and positive steps per segment. "
            "In the CLI repeat --q for each vertex or omit --intervals for one point."
        )
    parts = [np.linspace(a, b, intervals, endpoint=False) for a, b in itertools.pairwise(points)]
    return np.vstack([*parts, points[-1]])


def _signed(eigenvalues):
    if not np.isfinite(eigenvalues).all():
        raise ValueError("nonfinite phonon eigenvalues")
    return np.copysign(np.sqrt(np.abs(eigenvalues)), eigenvalues)


def _hermitian(d):
    adj = d.conj().swapaxes(-1, -2)
    if not np.allclose(d, adj, rtol=1e-11, atol=1e-8):
        raise ValueError("dynamical matrix is not Hermitian within tolerance")
    return (d + adj) * 0.5


@dataclass(frozen=True, eq=False)
class IFCs:
    """B[t,3*i+a,3*j+b] = d²E / dx(i,0,a) dx(j,R[t],b) in eV/Å²."""

    crystal: Crystal
    R: np.ndarray
    B: np.ndarray
    metadata: dict = field(default_factory=dict)
    forces: np.ndarray | None = None
    asr: float = field(init=False)
    reciprocity: float = field(init=False)

    def __post_init__(self):
        n = len(self.crystal)
        d = 3 * n
        r = _integer(self.R, "image translations")
        if r.ndim != 2 or r.shape[1] != 3 or not len(r):
            raise ValueError("expected nonempty translations of shape (T,3)")
        b = _real(self.B, "force constants")
        if b.shape != (len(r), d, d):
            raise ValueError(f"expected B of shape ({len(r)}, {d}, {d})")
        order = np.lexsort(r.T[::-1])
        r = r[order]
        if np.any(np.all(r[1:] == r[:-1], axis=1)):
            raise ValueError("duplicate translation")
        if not np.array_equal(r, -r[::-1]):
            raise ValueError("each translation must include its inverse")
        b = b[order]
        # Check reciprocity before any Hermitian eigensolver can hide an error.
        skew = 0.0
        for start in range(0, len(r), 64):
            s = slice(start, start + 64)
            skew = max(skew, float(np.max(abs(b[s] - b[::-1][s].swapaxes(1, 2)))))
        if skew > 1e-8:
            raise ValueError(f"IFCs violate reciprocity by {skew:.4g} eV/Å²")
        asr = abs(b.sum(axis=0).reshape(d, n, 3).sum(axis=1)).max()
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a JSON object")
        meta = json.loads(json.dumps(self.metadata, allow_nan=False))
        if self.forces is not None:
            f = _real(self.forces, "forces")
            if f.shape != (n, 3):
                raise ValueError("expected forces of shape (n,3)")
            object.__setattr__(self, "forces", _fixed(f))
        r.flags.writeable = b.flags.writeable = False
        object.__setattr__(self, "R", r)
        object.__setattr__(self, "B", b)
        object.__setattr__(self, "metadata", meta)
        object.__setattr__(self, "reciprocity", skew)
        object.__setattr__(self, "asr", float(asr))

    def diagnostics(self):
        """Raw sum-rule and reciprocity residuals. No projection or repair."""
        fmax = None if self.forces is None else float(np.linalg.norm(self.forces, axis=1).max())
        return {
            "atoms": len(self.crystal),
            "translations": len(self.R),
            "asr_eV_A2": self.asr,
            "reciprocity_eV_A2": self.reciprocity,
            "fmax_eV_A": fmax,
        }

    def iter_blocks(self) -> Iterator[Block]:
        """Yield each nonzero (i, j, R, 3x3 Cartesian block) without thresholding."""
        n = len(self.crystal)
        for shift, slab in zip(self.R, self.B, strict=True):
            r = tuple(map(int, shift))
            blocks = slab.reshape(n, 3, n, 3).swapaxes(1, 2)
            for i, j in zip(*np.nonzero(np.any(blocks != 0, axis=(2, 3)))):
                yield int(i), int(j), r, blocks[i, j]

    @classmethod
    def from_blocks(cls, crystal: Crystal, blocks: Iterable[Block], *, metadata=None, forces=None):
        """Collect final, unique blocks. Both reciprocal orientations are required."""
        n = len(crystal)
        tables = {}
        seen = set()
        for i, j, shift, block in blocks:
            sites = _integer((i, j), "site indices")
            r = _integer(shift, "translation")
            k = _real(block, "block")
            if sites.shape != (2,) or np.any(sites < 0) or np.any(sites >= n):
                raise ValueError("invalid site indices")
            if r.shape != (3,) or k.shape != (3, 3):
                raise ValueError("expected integer triplet and 3 by 3 block")
            key = tuple(map(int, r))
            i, j = map(int, sites)
            if (i, j, key) in seen:
                raise ValueError("duplicate image block")
            seen.add((i, j, key))
            if key not in tables:
                tables[key] = np.zeros((3 * n, 3 * n))
            tables[key][3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = k
        if not tables:
            tables[(0, 0, 0)] = np.zeros((3 * n, 3 * n))
        return cls(
            crystal,
            list(tables),
            np.stack(list(tables.values())),
            {} if metadata is None else metadata,
            forces,
        )

    def hessian(self, q, *, gauge="cell"):
        """Cartesian complex Fourier sum at one or several fractional q in eV/Å²."""
        q = _points(q)
        points = q.reshape(-1, 3)
        # Preserve very small nonzero q. Only the cell phase is periodic in q.
        phase = 2j * np.pi * ((points - np.rint(points)) @ self.R.T)
        # The exponent is private and dead after exp. Reuse its full complex buffer.
        np.exp(phase, out=phase)
        b = self.B.reshape(len(self.R), -1)
        d = self.B.shape[1]
        # The component views of a complex array have a two-double stride.
        # Pack each real operand once so both products can use dense BLAS.
        # Fill one component at a time to avoid two full complex temporaries.
        h = np.empty((len(points), d * d), dtype=np.complex128)
        h.real = np.ascontiguousarray(phase.real) @ b
        h.imag = np.ascontiguousarray(phase.imag) @ b
        h = h.reshape(-1, d, d)
        if gauge == "position":
            frac = self.crystal.positions @ np.linalg.inv(self.crystal.cell)
            u = np.repeat(np.exp(2j * np.pi * (points @ frac.T)), 3, axis=1)
            h *= u.conj()[:, :, None] * u[:, None, :]
        elif gauge != "cell":
            raise ValueError("gauge must be cell or position")
        return h.reshape(*q.shape[:-1], d, d)

    def dynamical_matrix(self, q, *, gauge="cell"):
        """Mass-weighted matrix in THz². No nonanalytic correction."""
        h = self.hessian(q, gauge=gauge)
        u = THZ / np.repeat(np.sqrt(self.crystal.masses), 3)
        # hessian() returns a new array, independent of the stored coefficients.
        h *= u[:, None]
        h *= u[None, :]
        return h

    def frequencies(self, q, *, batch=None, device="cpu", gauge="cell", workspace_bytes=None):
        """Signed THz for all 3n modes. Use mosaic.phonons.evaluate for execution details."""
        from .phonons import evaluate

        return evaluate(
            self, q, batch=batch, device=device, gauge=gauge, workspace_bytes=workspace_bytes
        ).frequencies

    def _numpy_frequencies(self, q, batch, gauge):
        points = q.reshape(-1, 3)
        n = self.B.shape[1]
        out = np.empty((len(points), n))
        # Keep large Fourier products efficient while bounding the temporary
        # arrays used by allclose and the Hermitian mean. Only d is modified.
        tile = max(1, (4 << 20) // (16 * n * n))
        for i in range(0, len(points), batch):
            sl = slice(i, i + batch)
            d = self.dynamical_matrix(points[sl], gauge=gauge)
            if len(d) <= tile:
                d = _hermitian(d)
            else:
                for j in range(0, len(d), tile):
                    part = slice(j, j + tile)
                    d[part] = _hermitian(d[part])
            out[sl] = _signed(np.linalg.eigvalsh(d))
            del d
        return out.reshape(*q.shape[:-1], -1)

    def mesh_frequencies(self, shape, *, batch=64):
        """Flat spectrum in mesh() order. Use one y,z Fourier plane at a time."""
        nx, ny, nz = _mesh_shape(shape)
        if type(batch) is not int or batch < 1:
            raise ValueError("batch must be a positive integer")
        d = self.B.shape[1]
        out = np.empty((nx, ny * nz, d))
        scale = THZ / np.repeat(np.sqrt(self.crystal.masses), 3)
        ry, rz = self.R[:, 1] % ny, self.R[:, 2] % nz
        for ix in range(nx):
            # At these q only, reducing a true translation modulo the mesh leaves
            # its phase invariant. Sum collisions, including negative translations.
            plane = np.zeros((ny, nz, d, d), dtype=complex)
            wx = np.exp(2j * np.pi * (ix / nx) * (self.R[:, 0] % nx))
            for t in range(0, len(self.R), 64):
                sl = slice(t, t + 64)
                np.add.at(plane, (ry[sl], rz[sl]), wx[sl, None, None] * self.B[sl])
            h = np.fft.ifft2(plane, axes=(0, 1), norm="forward").reshape(-1, d, d)
            for j in range(0, ny * nz, batch):
                sl = slice(j, j + batch)
                m = h[sl] * scale[:, None] * scale[None, :]
                out[ix, sl] = _signed(np.linalg.eigvalsh(_hermitian(m)))
            del plane, h
        return out.reshape(-1, d)

    def modes(self, q, *, gauge="cell"):
        """Signed THz and orthonormal mass-weighted eigenvectors as columns."""
        w, v = np.linalg.eigh(_hermitian(self.dynamical_matrix(q, gauge=gauge)))
        return _signed(w), v

    def save(self, filename):
        """Write a versioned, pickle-free archive. Refuse to overwrite existing files."""
        c = self.crystal
        data = {
            "format": FORMAT,
            "R": self.R,
            "B": self.B,
            "positions": c.positions,
            "cell": c.cell,
            "numbers": c.numbers,
            "masses": c.masses,
            "metadata": json.dumps(self.metadata, allow_nan=False),
        }
        if self.forces is not None:
            data["forces"] = self.forces
        with Path(filename).open("xb") as stream:
            np.savez_compressed(stream, **data)

    @classmethod
    def load(cls, filename):
        """Read a pickle-free MOSAIC IFC archive without any model dependencies."""
        hint = f"expected {FORMAT} archive. Use a .npz file from mosaic build or mosaic example."
        try:
            archive = np.load(filename, allow_pickle=False)
        except (ValueError, EOFError) as exc:
            raise ValueError(hint) from exc
        if isinstance(archive, np.ndarray):
            raise TypeError(hint)
        with archive as f:
            if str(f.get("format")) != FORMAT:
                raise ValueError(hint)
            crystal = Crystal(f["cell"], f["positions"], f["numbers"], f["masses"])
            return cls(crystal, f["R"], f["B"], json.loads(str(f["metadata"])), f.get("forces"))


class Backend(Protocol):
    """A model adapter only constructs IFCs. Phonon observables are shared."""

    def build(self, crystal: Crystal) -> IFCs: ...


def calculate(atoms, backend: Backend | str | Path = "auto", **options) -> IFCs:
    """Build IFCs from a structure path, ASE Atoms or Crystal.

    Pass a loaded backend, or use the same checkpoint and model options as plan().
    The backend must preserve the input gauge.
    """
    from .backends import _resolve

    c = _as_crystal(atoms)
    backend = _resolve(backend, options)
    if not callable(getattr(backend, "build", None)):
        raise TypeError("expected a model or an adapter implementing build(crystal)")
    result = backend.build(c)
    if not isinstance(result, IFCs) or any(
        not np.array_equal(getattr(c, k), getattr(result.crystal, k))
        for k in ("numbers", "masses", "positions", "cell")
    ):
        raise ValueError("backend changed the crystal, site order, masses or image gauge")
    return result
