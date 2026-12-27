# MOSAIC · Phonons from machine-learned potentials

MOSAIC builds harmonic interatomic force constants (IFCs) for periodic crystals.
It keeps the lattice translation of each interacting pair, so a single table
works for arbitrary wave vectors. Build it once with your machine-learned
interatomic potential (MLIP), then compute phonons with NumPy alone.

[Install a model](INSTALL.md) · [Silicon notebook](examples/silicon.ipynb) ·
[Python and CLI recipes](GUIDE.md) · [Release notes for 0.7.0](RELEASE.md)

## Five-minute quickstart

Download and unpack the [v0.7.0 source archive](https://github.com/brobingo10/MOSAIC/releases/download/v0.7.0/mosaic_ifc-0.7.0.tar.gz)
or use a checkout. Start in the directory containing `pyproject.toml`.
These commands use a POSIX shell and Python 3.12. The base package
supports Python 3.11+.
The example comes with MOSAIC and needs no model download or GPU.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
mosaic --version
mosaic example demo.npz
mosaic phonons demo.npz --q 0 .375 .3125
```

Look for `0.7.0` and a CSV row with three fractional reciprocal
coordinates followed by **12 frequencies in THz**. For this four-atom
La₂IrPt example they range from about **−0.4144 to 6.1914 THz**.
A negative value represents an imaginary mode. This example is unrelaxed.
Check forces before drawing conclusions about stability.

Inspect the table, interpolate a path, and export 512 mesh points.
Use fresh filenames when repeating commands.

```bash
mosaic inspect demo.npz --summary
mosaic phonons demo.npz --q 0 0 0 --q 0 .375 .3125 --intervals 40 -o path.csv
mosaic phonons demo.npz --mesh 8 8 8 -o mesh.csv
```

The same archive works in Python.

```python
from mosaic import IFCs

fc = IFCs.load("demo.npz")
print(fc.frequencies([0, 0.375, 0.3125]))
print(fc.mesh_frequencies((8, 8, 8)).shape)  # (512, 12)
```

## Build IFCs from a trained model

Follow the [CPU setup](INSTALL.md#silicon-tutorial) to run the
[silicon tutorial](examples/silicon.ipynb) or [short script](examples/silicon.py).
The tutorial uses the trained CHGNet fit supplied with its Python package,
checks its digest, builds IFCs and plots the dispersion and mesh distribution.

![Silicon frequencies along Γ–X–W–L–Γ and their distribution on an 8 × 8 × 8 mesh, calculated with CHGNet](examples/silicon.png)

For your own checkpoint, start with `mosaic identify FILE` and `mosaic backends`.
Both work with the base install. **Loading a model can execute code.** Use
a catalogued file or a digest from an independently trusted source.
[Choose the extra](INSTALL.md#choose-a-backend) and
[plan your first calculation](GUIDE.md#use-your-own-model) before building.

CPU and automatic engine selection are the defaults. Compatible fine-tuned
and independently trained models qualify by their [operators and graph](ACCELERATION.md#qualified-scope).
Naming MACE, NequIP or SevenNet enables the same planning as detection.
Use `--engine projected` for their previous named default.
[Execution controls](ACCELERATION.md) explain eligibility and fallback.

## Reference

[Model compatibility](COMPATIBILITY.md) · [IFC format and units](FORMAT.md) ·
[Derivations](DERIVATIONS.md) · [Validation](validation/README.md) ·
[Performance](PERFORMANCE.md) · [Research report](REPORT.md) ·
[Changelog](CHANGELOG.md) · [MIT license](LICENSE)

Model weights have their own licenses and citation requirements.
