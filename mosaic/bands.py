"""Labeled paths in the IFC reciprocal basis and signed harmonic dispersions."""

from __future__ import annotations

import csv
import re
import warnings
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ifc import Crystal, IFCs, _real
from .phonons import evaluate

_EXAMPLE = "--path 'GAMMA:0,0,0 X:.5,0,0'"
_SYMMETRY_HINT = f"Check the crystal and --symprec or supply a path, e.g. {_EXAMPLE}."


class SymmetryError(ValueError):
    """Automatic path construction failed for this structure or tolerance."""


@dataclass(frozen=True)
class Segment:
    """Rows [start:stop] include both endpoints, even at a shared vertex."""

    start: int
    stop: int
    start_label: str
    end_label: str
    break_before: bool


@dataclass(frozen=True, eq=False)
class BandPath:
    """Fractional q points, cumulative Cartesian distance in Å⁻¹ and labeled segments."""

    qpoints: np.ndarray
    distances: np.ndarray
    segments: tuple[Segment, ...]
    metadata: dict

    @property
    def ticks(self):
        """(Distance, label) pairs, with coincident left|right ticks at jumps."""
        ticks = [(0.0, self.segments[0].start_label)]
        for s in self.segments:
            if s.break_before:
                x, left = ticks[-1]
                ticks[-1] = (x, f"{left}|{s.start_label}")
            ticks.append((float(self.distances[s.stop - 1]), s.end_label))
        return tuple(ticks)


@dataclass(frozen=True, eq=False)
class BandStructure(BandPath):
    """All 3N signed frequencies in THz, ordered independently at each q."""

    frequencies: np.ndarray
    execution: dict = field(default_factory=dict)

    @property
    def units(self):
        return {"q": "fractional (IFC reciprocal basis)", "distance": "Å⁻¹", "frequency": "THz"}

    def plot(self, ax=None):
        """Draw on optional Matplotlib axes. Return the axes without calling show()."""
        from ._bands_plot import plot

        return plot(self, ax)

    def write_csv(self, stream):
        """Write to an open text stream. Use save(csv=...) to create a new file."""
        writer = csv.writer(stream, lineterminator="\n")
        modes = [f"nu_{j + 1}_THz" for j in range(self.frequencies.shape[1])]
        writer.writerow(
            ["segment", "break_before", "label", "distance_A^-1", "qx", "qy", "qz", *modes]
        )
        for i, s in enumerate(self.segments):
            for j in range(s.start, s.stop):
                label = s.start_label if j == s.start else s.end_label if j == s.stop - 1 else ""
                values = (self.distances[j], *self.qpoints[j], *self.frequencies[j])
                writer.writerow([i, int(s.break_before and j == s.start), label, *values])

    def save(self, *, csv=None, plot=None):
        """Write new CSV and/or vector graphics files. Never replace existing outputs."""
        if csv is None and plot is None:
            raise ValueError("specify a CSV or plot filename")
        # Reserve both names exclusively before writing either file. On failure
        # close streams first, then remove only the files created by this call.
        with ExitStack() as cleanup, ExitStack() as streams:
            if csv is not None:
                table = streams.enter_context(Path(csv).open("x", encoding="utf-8", newline=""))
                cleanup.callback(Path(csv).unlink, missing_ok=True)
            if plot is not None:
                image = streams.enter_context(Path(plot).open("xb"))
                cleanup.callback(Path(plot).unlink, missing_ok=True)
                from ._bands_plot import save_plot

                save_plot(self, image, Path(plot).suffix.lower())
            if csv is not None:
                self.write_csv(table)
            streams.close()
            cleanup.pop_all()


def _automatic(crystal, symprec):
    try:
        import seekpath
        import spglib
        from seekpath import get_path_orig_cell
    except ImportError as exc:
        raise ImportError(
            "Automatic paths require SeeK-path and spglib. Run python -m pip install "
            "'mosaic-ifc[bands]' "
            f"or use a labeled path such as {_EXAMPLE}."
        ) from exc

    # Different isotopes can break chemical symmetry. Assign positive species
    # IDs without rearranging the input sites or changing any stored masses.
    types = np.column_stack((crystal.numbers, crystal.masses))
    _, ids = np.unique(types, axis=0, return_inverse=True)
    fractional = np.linalg.solve(crystal.cell.T, crystal.positions.T).T
    structure = (crystal.cell, fractional, ids.reshape(-1) + 1)
    try:
        # get_path alone would give coordinates in a standardized primitive
        # basis. get_path_orig_cell also undoes the Cartesian rotation.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", seekpath.SupercellWarning)
            data = get_path_orig_cell(
                structure, recipe="hpkot", with_time_reversal=True, symprec=symprec
            )
        metadata = {
            "convention": "HPKOT",
            "seekpath_version": seekpath.__version__,
            "spglib_version": spglib.__version__,
            "symprec_angstrom": symprec,
            "with_time_reversal": True,
            "spacegroup_number": int(data["spacegroup_number"]),
            "spacegroup_international": data["spacegroup_international"],
            "bravais_lattice_extended": data["bravais_lattice_extended"],
            "is_supercell": bool(data["is_supercell"]),
        }
        vertices = []
        points = data["point_coords"]
        for a, b in data["path"]:
            if vertices and vertices[-1][0] != a:
                vertices.append(None)
            if not vertices or vertices[-1] is None:
                vertices.append((a, points[a]))
            vertices.append((b, points[b]))
        edges = list(_edges(vertices))
    except (MemoryError, ImportError):
        raise
    except Exception as exc:
        # spglib and SeeK-path have distinct, version-dependent error types.
        raise SymmetryError(
            f"Could not determine a reliable path ({exc}). {_SYMMETRY_HINT}"
        ) from exc
    if metadata["is_supercell"]:
        warnings.warn(
            "This IFC cell is nonprimitive. Labels refer to the associated primitive "
            "Brillouin zone. All input-cell branches are shown folded.",
            stacklevel=3,
        )
    return edges, metadata


def _parse_path(text):
    vertices = []
    for part in text.replace("|", " | ").split():
        if part == "|":
            vertices.append(None)
            continue
        label, _, coords = part.partition(":")
        try:
            vertices.append((label, [float(v) for v in coords.split(",")]))
        except ValueError as exc:
            raise ValueError(f"expected LABEL:qx,qy,qz, e.g. {_EXAMPLE}") from exc
    return vertices


def _edges(vertices):
    """Validate each connected group, including before and after a separator."""
    previous = None
    count = 0
    first = True
    for vertex in vertices:
        if vertex is None:
            if count < 2:
                raise ValueError("each connected path needs at least two labeled vertices")
            previous = None
            count = 0
            continue
        try:
            label, coords = vertex
        except (TypeError, ValueError) as exc:
            raise ValueError("expected (label, [qx, qy, qz]) pairs or None at a break") from exc
        if not isinstance(label, str) or not re.fullmatch(r"\w[\w.′'+-]*", label):
            raise ValueError("expected a nonempty point label, e.g. GAMMA or X_1")
        q = _real(coords, "fractional q")
        if q.shape != (3,):
            raise ValueError(f"expected three fractional q coordinates at {label}")
        if previous is not None:
            if np.array_equal(previous[1], q):
                raise ValueError(f"zero-length segment from {previous[0]} to {label}")
            yield previous, (label, q), count == 1 and not first
            first = False
        previous = label, q
        count += 1
    if count < 2:
        raise ValueError("each connected path needs at least two labeled vertices")


def band_path(crystal: Crystal, path="auto", *, intervals=40, symprec=1e-5) -> BandPath:
    """Choose and sample a path without evaluating force constants.

    Use 'auto', a string like 'GAMMA:0,0,0 X:.5,0,0', or a sequence of
    (label, fractional q) pairs. Separate disconnected groups with | in
    strings or None in sequences. symprec is the symmetry tolerance in Å.
    """
    if type(intervals) is not int or intervals < 1:
        raise ValueError("intervals must be a positive integer per segment")
    tol = _real(symprec, "symprec")
    if tol.ndim or tol <= 0:
        raise ValueError("symprec must be a positive tolerance in Å")
    if isinstance(path, str) and path == "auto":
        edges, metadata = _automatic(crystal, float(tol))
    else:
        edges = _edges(_parse_path(path) if isinstance(path, str) else path)
        metadata = {"convention": "explicit"}

    reciprocal = 2 * np.pi * np.linalg.inv(crystal.cell).T
    qpoints, distances, segments = [], [], []
    distance = 0.0
    for (a, qa), (b, qb), jump in edges:
        length = float(np.linalg.norm((qb - qa) @ reciprocal))
        end = distance + length
        if not np.isfinite(end) or end <= distance:
            raise ValueError(f"expected a finite positive segment length from {a} to {b}")
        start = len(segments) * (intervals + 1)
        segments.append(Segment(start, start + intervals + 1, a, b, jump))
        qpoints.append(np.linspace(qa, qb, intervals + 1))
        distances.append(np.linspace(distance, end, intervals + 1))
        distance = end  # No additional distance across a jump.
    metadata["intervals"] = intervals
    points = np.concatenate(qpoints)
    cumulative = np.concatenate(distances)
    points.flags.writeable = cumulative.flags.writeable = False
    return BandPath(points, cumulative, tuple(segments), metadata)


def band_structure(
    fc: IFCs,
    path="auto",
    *,
    intervals=40,
    symprec=1e-5,
    batch=None,
    device="cpu",
    workspace_bytes=None,
    fourier="auto",
) -> BandStructure:
    """Evaluate every mode on a labeled path. Device selection affects only frequencies."""
    p = band_path(fc.crystal, path, intervals=intervals, symprec=symprec)
    result = evaluate(
        fc, p.qpoints, device=device, batch=batch, workspace_bytes=workspace_bytes, fourier=fourier
    )
    result.frequencies.flags.writeable = False
    return BandStructure(
        p.qpoints, p.distances, p.segments, p.metadata, result.frequencies, result.execution
    )
