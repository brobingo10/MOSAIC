"""Saved-table band outputs, dependency diagnostics and command envelopes."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mosaic import IFCs, path
from mosaic.bands import band_structure
from mosaic.cli import main
from tests.test_phonon_bands import silicon, table

MANUAL = "GAMMA:0,0,0 X:.5,0,0 | L:0,0,.5 Γ:0,0,0"


def invoke(*args):
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        status = 0
        try:
            main(list(map(str, args)))
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), err.getvalue()


class BandOutputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fc = Path(tmp.name) / "demo.npz"
        self.csv = self.fc.with_name("dispersion.csv")
        self.pdf = self.fc.with_name("dispersion.pdf")
        self.assertEqual(invoke("example", self.fc)[0], 0)

    def reply(self, *args, code=None):
        status, out, err = invoke("bands", *args, "--json")
        self.assertEqual(len(out.splitlines()), 1)
        data = json.loads(out)
        json.dumps(data, allow_nan=False)
        self.assertEqual(data["schema"], "mosaic.cli/1")
        self.assertEqual(data["command"], "bands")
        self.assertNotIn("Traceback", err)
        if code is None:
            self.assertEqual(status, 0, (data, err))
            self.assertTrue(data["ok"])
            self.assertIsNone(data["error"])
            return data["result"], err
        self.assertNotEqual(status, 0)
        self.assertFalse(data["ok"])
        self.assertIsNone(data["result"])
        self.assertEqual(data["error"]["code"], code)
        self.assertTrue(data["error"]["hint"])
        return data["error"]["message"]

    def test_default_path_and_svg(self):
        svg = self.pdf.with_suffix(".svg")
        result, _ = self.reply(self.fc, "-o", self.csv, "--plot", svg)
        self.assertEqual(result["path"]["convention"], "HPKOT")
        self.assertEqual(result["segments"], 7)
        self.assertEqual(result["points"], 287)
        self.assertEqual(len(self.csv.read_text(encoding="utf-8").splitlines()), 288)
        self.assertIn("<svg", svg.read_text(encoding="utf-8"))

    def test_manual_csv_and_json_without_symmetry_or_plotting(self):
        with patch.dict(sys.modules, {"seekpath": None, "matplotlib": None, "torch": None}):
            args = [self.fc, "--path", MANUAL, "--intervals", 3, "--batch", 1]
            status, out, _ = invoke("bands", *args)
            self.assertEqual(status, 0)
            self.assertEqual(len(list(csv.DictReader(io.StringIO(out)))), 8)
            result, _ = self.reply(*args, "-o", self.csv)
            self.assertEqual(self.csv.read_text(encoding="utf-8"), out)
            self.assertEqual(result["csv"], str(self.csv))
            self.assertIsNone(result["plot"])
            self.assertEqual(result["points"], 8)
            self.assertEqual(result["modes"], 12)
            self.assertEqual(result["ticks"][-1][1], "Γ")
            self.assertEqual(result["breaks"], 1)
            self.assertLess(result["frequency_min"], 0)
            self.assertNotIn("frequencies", result)

    def test_missing_dependencies_leave_no_files(self):
        with patch.dict(sys.modules, {"seekpath": None, "matplotlib": None}):
            sys.modules.pop("mosaic._bands_plot", None)
            msg = self.reply(self.fc, "-o", self.csv, code="missing_dependency")
            self.assertIn("SeeK-path and spglib", msg)
            self.assertIn("'python -m pip install mosaic-ifc'", msg)
            self.assertIn("--path", msg)
            msg = self.reply(
                self.fc,
                "--path",
                MANUAL,
                "-o",
                self.csv,
                "--plot",
                self.pdf,
                code="missing_dependency",
            )
            self.assertIn("Matplotlib", msg)
            self.assertIn("'python -m pip install mosaic-ifc'", msg)
            self.assertIn("--plot", msg)
            self.assertFalse(self.csv.exists())
            self.assertFalse(self.pdf.exists())

    def test_output_collisions_and_cleanup(self):
        args = [self.fc, "--path", MANUAL, "-o", self.csv, "--plot", self.pdf]
        self.pdf.write_bytes(b"keep")
        self.reply(*args, code="output_exists")
        self.assertEqual(self.pdf.read_bytes(), b"keep")
        self.assertFalse(self.csv.exists())
        bands = band_structure(IFCs.load(self.fc), MANUAL)
        with self.assertRaises(FileExistsError):
            bands.save(csv=self.csv, plot=self.pdf)
        self.assertFalse(self.csv.exists())
        with self.assertRaises(FileExistsError):
            bands.save(csv=self.csv, plot=self.csv)
        self.assertFalse(self.csv.exists())
        self.csv.write_text("keep")
        status, _, err = invoke("bands", *args)
        self.assertNotEqual(status, 0)
        self.assertIn("new output path", err)
        self.assertEqual(self.csv.read_text(), "keep")

    def test_handled_errors(self):
        for args in [
            [],
            [self.fc, "--intervals", "x"],
            [self.fc, "--path", "bad"],
            [self.fc, "--symprec", "nan"],
            [self.fc, "--batch", 0, "--path", MANUAL],
        ]:
            with self.subTest(args):
                self.reply(*args, code="invalid_arguments")
        self.reply(self.csv, code="io_error")
        self.csv.write_text("not an archive")
        self.reply(self.csv, code="invalid_archive")

    def test_phonons_file_and_intervals(self):
        vertices = [[0, 0, 0], [0.5, 0, 0.5], [0.4, 0.3, 0.6]]
        np.savetxt(self.csv, vertices)
        status, out, _ = invoke("phonons", self.fc, "--file", self.csv, "--intervals", 4)
        self.assertEqual(status, 0)
        data = np.loadtxt(io.StringIO(out), delimiter=",", skiprows=1)
        self.assertEqual(data.shape, (9, 15))
        np.testing.assert_allclose(data[:, :3], path(vertices, 4))

    def test_symmetry_diagnostics_off_stdout(self):
        archive = self.fc.with_name("conventional.npz")
        table(silicon(conventional=True)).save(archive)
        result, err = self.reply(archive, "--symprec", "1e-4")
        self.assertIn("folded", err)
        self.assertTrue(result["path"]["is_supercell"])
        self.assertEqual(result["path"]["symprec_angstrom"], 1e-4)
        self.assertEqual(result["modes"], 24)
        with patch("seekpath.get_path_orig_cell", side_effect=ValueError("no symmetry")):
            self.assertIn("--path", self.reply(self.fc, code="symmetry_failed"))

    def test_short_segments_keep_tick_positions_without_overlap(self):
        from matplotlib.figure import Figure

        route = "A:0,0,0 B:.5,0,0 | C:0,0,.5 D:0,0,.501 | E:0,0,0 F:0,.5,0"
        b = band_structure(table(silicon()), route, intervals=2)
        fig = Figure(figsize=(3.45, 2.45), layout="constrained")
        ax = b.plot(fig.subplots())
        fig.draw_without_rendering()
        np.testing.assert_allclose(ax.get_xticks(), [x for x, _ in b.ticks])
        labels = ax.get_xticklabels()
        self.assertFalse(labels[1].get_window_extent().overlaps(labels[2].get_window_extent()))

    def test_axes_negative_modes_and_disconnected_curves(self):
        from matplotlib.figure import Figure

        b = band_structure(table(silicon()), MANUAL, intervals=3)
        ax = Figure().subplots()
        self.assertIs(b.plot(ax=ax), ax)
        self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["Γ", "X|L", "Γ"])
        self.assertLess(ax.get_ylim()[0], 0)
        self.assertTrue(any(np.all(np.array(line.get_ydata()) == 0) for line in ax.lines))
        curves = [line for line in ax.lines if len(line.get_xdata()) == 4]
        self.assertEqual(len(curves), 12)
        for i, line in enumerate(curves):
            s = b.segments[i // 6]
            np.testing.assert_equal(line.get_xdata(), b.distances[s.start : s.stop])
            np.testing.assert_equal(line.get_ydata(), b.frequencies[s.start : s.stop, i % 6])

    def test_vector_output_and_failed_pair(self):
        args = [self.fc, "--path", MANUAL, "--plot"]
        bad = self.pdf.with_suffix(".txt")
        self.reply(*args, bad, "-o", self.csv, code="invalid_arguments")
        self.assertFalse(self.csv.exists())
        self.assertFalse(bad.exists())
        result, _ = self.reply(*args, self.pdf, "-o", self.csv)
        self.assertEqual(result["plot"], str(self.pdf))
        self.assertTrue(self.pdf.read_bytes().startswith(b"%PDF"))
        svg = self.pdf.with_suffix(".svg")
        status, out, err = invoke("bands", *args, svg)
        self.assertEqual(status, 0, err)
        self.assertIn("12 modes", out)
        self.assertIn("<svg", svg.read_text(encoding="utf-8"))
