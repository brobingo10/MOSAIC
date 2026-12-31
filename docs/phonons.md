# Phonon dispersions from one IFC table

The default installation includes automatic paths and PDF/SVG export.
Run `mosaic tui --example` for an interactive session or use the commands
below to save a labeled dispersion and a mesh.

```sh
pip install mosaic-ifc
mosaic example demo.npz
mosaic bands demo.npz --path auto -o bands.csv --plot bands.pdf
mosaic phonons demo.npz --mesh 12 12 12 -o mesh.csv
```

The band table has 287 rows, seven segments and 12 signed frequencies per
row. The mesh has 1,728 points. The example is unrelaxed. Treat negative
frequencies as imaginary modes and check the structure, forces and model
before interpreting them.

At Γ and very small nonzero q, FP64 summation and diagonalization
can give tiny translational modes either sign. The signed square root is
ill-conditioned at zero. Compare `nu * abs(nu)` in THz², inspect
`fc.diagnostics()` for acoustic and reciprocity residuals and check the
mass-weighted displacement patterns with `fc.modes(q)`. A soft optical
mode can also be close to zero. Keep all signs when reporting results.

Use fresh filenames. The commands refuse to replace existing files. With
neither `-o` nor `--plot`, `bands` writes CSV to stdout. With either option
it prints a short summary. The plot can be a PDF or SVG. File export works
without a display.

In the 1.0.0 terminal, choose SVG for interactive viewing.
Open a saved plot with `mosaic tui bands.svg` or press **o** in Results.
Press **n** to save a full-resolution PNG beside the SVG, even if the
terminal cannot show pictures. See the [viewer controls](../tui/README.md#display-and-files).

## Start from a crystal

Install the extra for your model as described in the [model setup](../README.md#use-your-own-model).
Use one fully periodic frame. Loading a checkpoint can execute code. Set
`MODEL` to a trusted local file and `TRUSTED_SHA256` to its independently
verified digest. Include any model-specific options on the build command.

```sh
mosaic build cell.extxyz fc.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256"
mosaic bands fc.npz --path auto -o crystal.csv --plot crystal.pdf
```

No supercell choice is needed. Only the build needs the potential. Copy the
archive to an analysis environment to evaluate more paths or meshes offline.

```python
import os
import mosaic
from mosaic.bands import band_structure

atoms = "cell.extxyz"  # An ASE Atoms or mosaic.Crystal also works.
backend = mosaic.load_backend(checkpoint=os.environ["MODEL"], sha256=os.environ["TRUSTED_SHA256"])
fc = mosaic.calculate(atoms, backend)
fc.save("python-ifc.npz")
bands = band_structure(fc, path="auto")
bands.plot()
```

For a runnable example without trained weights, install the `graph` extra
with `python -m pip install 'mosaic-ifc[graph]'` and run
`python -m examples.phonon_bands` at the source root.
The [example](../examples/phonon_bands.py) builds primitive silicon with
an **untrained** site energy. Its frequencies only demonstrate the interface.

## Reuse an archive in Python

```python
import mosaic
from mosaic.bands import band_structure

fc = mosaic.IFCs.load("demo.npz")
bands = band_structure(fc, path="auto")
ax = bands.plot()  # Or bands.plot(ax=existing_axes)
print(bands.ticks, bands.units, bands.metadata)
bands.save(csv="from-python.csv", plot="from-python.svg")
mesh = fc.mesh_frequencies((12, 12, 12))
```

`plot()` returns Matplotlib axes and leaves display to the caller. Use
`bands.save(plot=...)` directly for headless export. `bands.write_csv(stream)`
accepts an open text stream. The file-oriented `save` method creates new
outputs exclusively and cleans up its files if a paired export fails.

`band_structure(fc, path="auto", intervals=40, symprec=1e-5, device="cpu")` returns
a `BandStructure`. For the path alone use `mosaic.bands.band_path(fc.crystal, ...)`
with the same path, interval and tolerance options.

| Attribute | Meaning |
| --- | --- |
| `qpoints` | Shape `(P, 3)` in the fractional reciprocal basis of the original IFC cell |
| `distances` | Shape `(P,)` in Å⁻¹, starting at zero |
| `frequencies` | Shape `(P, 3*N)` for the N input atoms, signed THz |
| `segments` | Each `Segment` gives `start`, exclusive `stop`, `start_label`, `end_label` and `break_before` |
| `ticks` | Ordered `(distance, label)` pairs. A jump has a combined label such as `U\|K` |
| `units` | Units for `q`, `distance` and `frequency` |
| `metadata` | Path convention, sampling and automatic symmetry information |
| `execution` | Actual device, Fourier backend, eigensolver, batch and fallback reason |

The numerical arrays are read-only. Each segment has `intervals + 1` rows,
including both endpoints. Use
`--intervals 80` for finer sampling. A connected vertex appears in both
adjacent segments. A jump keeps both different q points at the same distance.
For a segment `s`, take `bands.frequencies[s.start:s.stop]` and the corresponding
slice of `distances`. Plot each segment separately. The default figure uses
dashed vertical guides at jumps and a dashed horizontal line at zero.

## Export to Phonopy

Install the optional dependency with `python -m pip install 'mosaic-ifc[phonopy]'`.
In Python, fold a saved table into a diagonal supercell and save the compact
force constants in Phonopy YAML.

```python
from mosaic import IFCs
from mosaic.phonopy import fold_to_phonopy

fc = IFCs.load("fc.npz")
ph = fold_to_phonopy(fc, (3, 2, 2))
ph.save("phonopy_params.yaml", settings={"force_constants": True})
```

This one-way export combines periodic images. Exact phase agreement is
guaranteed only when each fractional q component times its corresponding
repeat is an integer. Keep the original MOSAIC archive for arbitrary q points.

## Choose a device

The terminal starts bands and single q points on the preferred visible
GPU when the solver supports the archive size. A mesh always uses the CPU
FFT. The **Analysis device** field is independent of the device used to build
the archive. Press **Enter** on a CPU-only field for details. Run
[`mosaic devices`](models.md#checking-gpu-visibility) to inspect the runtime.

In CLI and Python scripts, omitting the device keeps the NumPy CPU calculation.
Select `auto` for
size and eligibility checks or `cuda:0` to require a GPU solve on the first
visible NVIDIA device. Bare `cuda` selects PyTorch's current CUDA device.
Device numbers follow `CUDA_VISIBLE_DEVICES`. Label selection, CSV and
plotting always run on the CPU. No checkpoint, calculator or ASE is needed.

```sh
mosaic example sample.npz
mosaic bands sample.npz --path auto --device auto -o auto.csv --plot auto.pdf --json
mosaic bands sample.npz --path auto --device cpu -o cpu.csv
mosaic bands sample.npz --path auto --device cuda:0 -o gpu.csv --json
mosaic phonons sample.npz --q 0 .375 .3125 --device auto --json
mosaic phonons sample.npz --file points.txt --device cuda:0 -o points.csv
```

Each row of `points.txt` contains three whitespace-separated fractional
coordinates. For regular meshes `--device auto` and `cpu` keep the CPU plane
FFT. Explicit CUDA with `--mesh` is unsupported. Eigenvectors remain available
through `fc.modes` on CPU.

```python
from mosaic import IFCs
from mosaic.bands import band_structure
from mosaic.phonons import evaluate

fc = IFCs.load("sample.npz")
bands = band_structure(fc, path="auto", device="auto")
print(bands.execution)
q = [[0.137, -0.249, 0.351], [0, 0, 0]]
result = evaluate(fc, q, device="auto", gauge="position")
print(result.frequencies, result.execution)
nu = fc.frequencies(q, device="cpu")  # Array only
```

CUDA requires CUDA-enabled PyTorch, NVRTC, the NVIDIA driver and, for
larger matrices, cuSOLVER with XsyevBatched. The automatic solver gate
targets PyTorch 2.10.0 built for CUDA 12.8 and capability 12.0.
The matrix order is three times the number of input atoms. The warp solver
supports orders through 32. Larger orders use cuSOLVER through 256
(85 atoms maximum). Automatic GPU selection stops at 96 (32 atoms).
Neither interface truncates a larger cell.

Automatic selection leaves short requests on CPU to avoid import and
initialization costs. Its conservative heuristics require at least 64 points
and at least 134,217,728 matrix entries across all points, or 131,072 entries
when CUDA is already initialized. The thresholds are provisional and are
not measured break-even points. CUDA initialization alone does not guarantee
warm kernels. Check the selected route and time your own workload.
Unavailable dependencies, device restrictions and a rejected memory plan
can also keep `auto` on CPU. Explicit CUDA fails on refusal. Allocation,
execution, convergence and numerical failures propagate without a CPU retry.

The default CUDA route uploads the signed real coefficient table once per
call, forms double-precision phase products on the device and checks the
complex mass-weighted matrices before diagonalization. In the position gauge
only the translation phase uses reduced q. The basis phase uses the original
q. To evaluate host Fourier sums with the CUDA solver, set
`fourier="cpu"` in `evaluate` or `band_structure`, or pass `--fourier cpu`.
This option also works for tables too large to upload.

Use `batch` (`--batch`) as a ceiling. Defaults are 64 on CPU and 8192 on CUDA.
The GPU planner can reduce the batch. The default 256 MiB
`workspace_bytes` (`--workspace-bytes`) covers explicit device allocations,
including resident coefficients, phase and product buffers, matrices,
eigenvalues, flags and the larger of the full and final cuSOLVER workspaces.
Host solver scratch has a separate 128 MiB limit. The original host table,
input, host output, allocator reservations, driver context and internal
library allocations such as cuBLAS workspaces require additional memory.
For a refused upload, increase the budget if memory permits or choose CPU
Fourier assembly. The budget does not cap total process memory.

### Repeated wave-vector lists

Use a CUDA session to keep one immutable table and its solver handle
between calls. Admission and upload occur on the first call. The same
device and gauge are used throughout. Each call uses the caller's current
stream on that device and returns a host array before the next call.
Use the session serially. Create a new one for a different table.

```python
from mosaic.gpu import PreparedSpectrum

with PreparedSpectrum(fc, device="cuda:0", workspace_bytes=256 << 20) as op:
    first = op.frequencies(q)
    second = op.frequencies([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
    print(op.last)
```

Leaving the context or calling `close()` releases the session's references
and solver handle. PyTorch can retain its context and cached allocator
blocks. No IFC table is cached globally.

## How to read the path

- Automatic paths use the [SeeK-path original-cell interface](https://seekpath.readthedocs.io/en/latest/maindoc.html#k-point-path-for-non-standard-unit-cells)
  and the [Hinuma et al. (HPKOT) convention](https://doi.org/10.1016/j.commatsci.2016.10.015).
  The implementation was checked with SeeK-path 2.2.2 and
  [spglib](https://spglib.readthedocs.io/) 2.8.0. It uses time reversal
  because the real IFCs give conjugate dynamical matrices at q and −q.
  Each distinct (atomic number, mass) pair identifies a species for path
  selection. The original atoms, masses, translations and IFC blocks stay intact.
- With lattice vectors as rows of A in Å, the reciprocal rows are
  B = 2π A⁻ᵀ. The distance increment is the Cartesian norm of Δq B.
  The path keeps the original-cell fractional q coordinates, even outside
  the first Brillouin zone. Wrapping them would change the path lengths.
- For a **nonprimitive cell**, including a centered conventional cell or a
  supercell, the labels describe the associated primitive Brillouin zone.
  The same points expressed in the input basis can include reciprocal lattice
  vectors of that cell. MOSAIC warns and retains **all folded input-cell
  branches**. It performs no unfolding. For example, diamond Si gives six
  branches for two atoms and 24 for the eight-atom conventional cell.
- The crystallographic symmetry selects a route. A potential may have less
  symmetry. Every point is evaluated with at most `--batch` waves per
  eigensolver call. At each q, modes are in
  ascending frequency order. Connecting the same column across a crossing
  does not track eigenvectors. There is no relaxation, acoustic projection,
  smoothing, stability classification or long-range correction.
- `--symprec` controls the spglib distance tolerance in Å, default `1e-5`.
  Small distortions within tolerance can make labels approximate. Inspect
  the reported symmetry and any warnings, especially near a change of
  lattice class. Check the input geometry before changing the tolerance.

## Give an explicit path

If symmetry detection fails or another direction is of interest, use
fractional vertices in the input reciprocal basis. Quote the whole path.
The vertical bar marks a jump. An explicit path skips symmetry detection.

```sh
mosaic bands demo.npz --path 'GAMMA:0,0,0 X:.5,0,0 | Y:0,.5,-.5 GAMMA:0,0,0' --intervals 20 -o custom.csv
```

Python also accepts that string or a sequence of labeled vertices with
`None` between disconnected groups.

```python
route = [
    ("GAMMA", [0, 0, 0]),
    ("X", [0.5, 0, 0]),
    None,
    ("Y", [0, 0.5, -0.5]),
    ("GAMMA", [0, 0, 0]),
]
custom = band_structure(fc, path=route, intervals=20)
```

Each connected group needs at least two vertices. Use short labels such as
`GAMMA`, `Γ` or `X_1`. The plot typesets common Greek names and subscripts.
Explicit labels are supplied by the caller and carry no symmetry inference.
The original `mosaic.path(vertices, intervals)` and `mosaic phonons` options
`--q`, `--file` and `--mesh` remain available for unlabeled data.

## CSV and JSON

The CSV has a header and one row per sample. Group by zero-based `segment`.
`break_before` is 1 only on the first row after a jump. `label` is empty in
the interior. `distance_A^-1` is cumulative distance in Å⁻¹. `qx,qy,qz` are
fractional coordinates. `nu_1_THz` through `nu_3N_THz` are the signed modes,
with 3N replaced by the actual mode count.

```sh
python -m mosaic bands demo.npz --json -o data.csv --plot dispersion.pdf
```

With `--json`, stdout contains one UTF-8 JSON object. Diagnostics and warnings
go to stderr. The envelope has `schema` equal to `mosaic.cli/1`, `command` equal
to `bands` or `phonons` and a Boolean `ok`. On success the exit status is zero, `error` is
null and `result` contains the following fields. Numerical arrays stay in the
requested CSV. Without output paths, only the summary is returned.

| Result fields | Meaning |
| --- | --- |
| `ifc`, `csv`, `plot` | Input and output paths relative to the caller or absolute as supplied. Omitted outputs are null |
| `points`, `modes`, `segments`, `breaks` | Row count, modes per row, segment count and number of jumps |
| `ticks` | Array of `[distance, label]` pairs |
| `frequency_min`, `frequency_max`, `units` | Signed extrema and the same units as in Python |
| `path` | Python metadata. Contains `convention` (`HPKOT` or `explicit`) and `intervals` |
| `execution` | Same fields as `bands.execution` or `evaluate(...).execution` |

For example, the following `execution` object describes a small automatic
request from a fresh process.

```json
{"requested_device":"auto","selected_device":"cpu","fourier":"numpy","eigensolver":"numpy","batch":64,"fallback_reason":"CUDA startup cost for this workload"}
```

The Fourier backend is `numpy`, `cuda` or `numpy_fft`. The eigensolver is
`numpy`, `warp` or `cusolver`. A CUDA solve reports `buffer_bytes`,
`device_scratch` and `host_scratch` in bytes. A null `fallback_reason` means
no fallback occurred. The `phonons` summary omits `plot`, path-specific
fields and distance units. Its CSV keeps the original q and frequency
columns.

Automatic path metadata also records `seekpath_version`, `spglib_version`,
`symprec_angstrom`, `with_time_reversal`, `spacegroup_number`,
`spacegroup_international`, `bravais_lattice_extended` and `is_supercell`.
For example, `is_supercell: true` flags folded branches.

On a handled failure the exit status is 2, `result` is null and
`error` supplies `code`, `message` and `hint`. The codes are
`invalid_arguments`, `missing_dependency`, `symmetry_failed`,
`invalid_archive`, `output_exists`, `io_error`, `device_unavailable`, `memory_error` and
`calculation_failed`. With `--help --json`, help goes to stderr and the
successful result is `{"help": true}`.
