# MOSAIC

Build image-resolved harmonic force constants (IFCs) from a periodic local
energy model, then reuse the saved table for phonons at new wave vectors.
The **mosaic-ifc** distribution includes the Python API, the **mosaic**
command, an interactive terminal, automatic band paths and PDF/SVG plots.

## Install and open the terminal

**1.0.2** puts MACE energy head selection directly in **Build settings**.
Multithreaded CPU contractions and automatic
CPU and CUDA selection remain available for eligible MACE, NequIP and SevenNet fits.
See the [release notes](CHANGELOG.md) for changes and limitations.

Use Python 3.11 or newer. Try the included La₂IrPt example without a model,
ASE, PyTorch or a GPU.

```sh
python -m pip install --upgrade mosaic-ifc
mosaic tui --example
```

Press **Enter** on **Calculate bands** to save a 287-row CSV and an SVG
plot in `./mosaic-results`. Press **f** for the file paths and **q** to quit.
On a terminal with Kitty graphics, press **o** to enlarge the plot,
**+** or **−** to zoom and **Esc** to return. Press **n** to save a PNG
even over plain SSH. To reopen a saved plot without recalculating, run
`mosaic tui mosaic-results/demo.svg` or choose the SVG or PNG in Setup.

Run `mosaic tui fc.npz` to open a saved file. The equivalent `mosaic-tui`
command and `python -m mosaic tui` use the same environment. To select a
different installation, use **e**, `--python` or `--mosaic`.

The terminal checks the selected Python environment and prefers its first
usable CUDA device for builds, bands and single q points. A single visible
GPU appears as **cuda:0**. Use **← →** on the device field to change it.
The build and analysis devices are independent. Mesh FFTs run on CPU.
When only CPU is available, press **Enter** on the device field for details.
Run [`mosaic devices`](docs/models.md#checking-gpu-visibility) in a shell or
`mosaic.device_info()` in Python to check the interpreter, PyTorch build and
visible GPUs. For a fresh GPU environment, choose a
[CUDA-enabled PyTorch build](https://pytorch.org/get-started/previous-versions/)
that supports your GPU and driver. Install it before the model extras.

![MOSAIC in Kitty showing the example dispersion, seven segments and three jumps](https://raw.githubusercontent.com/brobingo10/MOSAIC/v0.7.4/docs/terminal.png)

Terminals that confirm Kitty graphics can show the figure inline. Text-only
terminals show signed frequencies
and paths to the saved files. Press **s** to browse samples and **g** to jump to
a row. Press **p** to edit the band path and reuse the same IFC file.

Linux x86-64 and ARM64 wheels include the executable. They require no Rust
compiler or first-run download. Other POSIX source builds use Cargo. On
Windows use WSL for the terminal. The Python API and CLI also work on native
Windows. See the [terminal guide](tui/README.md).

### Installation options

To upgrade an existing installation, run `python -m pip install --upgrade mosaic-ifc`.
As of 0.7.3, pip installs SeeK-path, spglib and Matplotlib by default.
Older commands using `[bands]` or `[plots]` still work.

For an isolated environment, run the following in a POSIX shell.

```sh
python3.12 -m venv reader
. reader/bin/activate
python -m pip install mosaic-ifc
```

You can also run `reader/bin/mosaic-tui` without activation. To install
from a local checkout, use `python -m pip install .` at the source root.

## First frequencies and dispersion

Use new filenames on every run.

```sh
mosaic example demo.npz
mosaic phonons demo.npz --q 0 .375 .3125
mosaic phonons demo.npz --mesh 8 8 8 -o mesh.csv
mosaic bands demo.npz --path 'GAMMA:0,0,0 X:.5,0,0 | L:.5,.5,.5 GAMMA:0,0,0' -o manual.csv
```

The CSV row at the first q contains three fractional coordinates and 12
signed frequencies from about −0.4144 to 6.1914 THz. Negative values denote
imaginary modes. This four-atom La₂IrPt example is unrelaxed. Inspect the
forces with `mosaic inspect demo.npz --summary` before interpreting stability.
The mesh has 512 points. The vertical bar in a manual path marks a jump.

Export a labeled dispersion from the same table. Choose a `.pdf` or `.svg`
filename. No display is required.

```sh
mosaic bands demo.npz --path auto --device auto -o demo.csv --plot demo.pdf --json
```

Expect **287 rows, seven segments, three jumps and 12 modes**. SeeK-path and
spglib select a path using symmetry. Coordinates remain in the original
reciprocal basis. Nonprimitive cells retain all folded branches. Endpoints
repeat at shared vertices. Plot each segment separately. Frequencies are
sorted independently at each q without tracking eigenvectors. No relaxation,
acoustic correction, unfolding or clipping is applied.

```python
from mosaic import IFCs, path

fc = IFCs.load("demo.npz")
q = path([[0, 0, 0], [0, 0.375, 0.3125]], 40)
print(fc.frequencies(q).shape)  # (41, 12)
print(fc.mesh_frequencies((8, 8, 8)).shape)  # (512, 12)
```

## Use your own model

In an environment with your model runtime and MOSAIC installed, run

```sh
mosaic tui --structure cell.extxyz --model-dir ./my-potentials
```

**Scan model folder** lists models in the folder and its subfolders without
loading them. Choose a fit to open **Build settings**. For a multi-head
MACE fit, use **←** or **→** on **Energy head**, then press **Tab**.

Press **Enter** on **Load model and plan**. Review the plan before choosing
**Build IFCs**. The terminal checks the identity of the model and any
template automatically. Only load files you trust, since some formats can
run code.

Start a separate environment for each family. The following CPU workflow
uses a **local** catalogued MACE-OMAT-0-medium file in `my-potentials/`.
MOSAIC never downloads weights. Supply a single, fully periodic ASE-readable
structure in Å. Here we reuse the geometry from the previous example.
The source archive also contains `examples/la.extxyz`.

```sh
python3.12 -m venv mace-env
. mace-env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install 'mosaic-ifc[mace]'
python -m pip check
# Example for a job with four CPU cores available
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MOSAIC_MODEL_DIR="$PWD/my-potentials"
mosaic models list --json
mosaic models info mace-omat-0-medium --json
python -c 'from mosaic import IFCs; IFCs.load("demo.npz").crystal.to_ase().write("cell.extxyz")'
mosaic plan cell.extxyz --model mace-omat-0-medium --json
mosaic build cell.extxyz fc.npz --model mace-omat-0-medium --json
mosaic bands fc.npz --path auto --device cpu -o calculated.csv --json
mosaic phonons fc.npz --q 0 .375 .3125 --json
```

Only plan and build need the model here. You can also run the final
`phonons` command in the `reader` environment. For your own MACE fit, set `MODEL` to its
path. In scripts, `--trust-checkpoint` lets you load a file you trust without
a checksum. You can still use `--sha256` to require an exact file.

```sh
. mace-env/bin/activate
mosaic identify "$MODEL"
mosaic plan cell.extxyz --checkpoint "$MODEL" --trust-checkpoint --summary
mosaic build cell.extxyz private.npz --checkpoint "$MODEL" --trust-checkpoint --summary
mosaic inspect private.npz --summary
```

Use the environment for your fit and repeat selection flags on every
command. Bare weights need a matching architecture via `--config` or
a separately authorized `--template`. Add `weights` for safetensors.
Check `architecture` and `reason` in `mosaic identify` or press
**i** on a model in the terminal. **Required** means the file lacks a
usable constructor. The build settings show which inputs you can supply.
**Unsupported** identifies a format or energy head that needs a different
export. See [local model formats and recovery](docs/models.md#what-the-header-can-tell-you).

In scripts, [choose an energy head](docs/models.md#choose-a-mace-energy-head)
for multi-head MACE fits with `--head NAME` or `head="NAME"`. Single-head
fits need no selection. Once selected, the head is fixed for the entire
calculation. Eligible two-layer MACE fits can use CPU and CUDA optimizations
with or without density normalization and ZBL repulsion.

Older native MACE fits can load on CPU even if nested e3nn programs were
saved on CUDA. MOSAIC preserves each saved neighbor average. Selected
unfrozen NequIP 0.5 and 0.6 scripts load with the current NequIP extra.
Use the matching deployment as the template for legacy NequIP tensors.

In Python, reuse the loaded backend unchanged.

```python
import os
import mosaic

model = mosaic.load_backend(checkpoint=os.environ["MODEL"], trust_checkpoint=True)
print(mosaic.execution_summary(mosaic.plan("cell.extxyz", model)))
fc = mosaic.calculate("cell.extxyz", model)
print(fc.metadata["engine"], fc.diagnostics())
fc.save("python.ifc.npz")
```

### Existing ASE calculator

For supported native MACE, NequIP, SevenNet and CHGNet calculators, use
the live model attached to a fully periodic `atoms` object. Install the
matching model extra in the calculator's environment.

```python
import mosaic
from mosaic.bands import band_structure

fc = mosaic.from_ase(atoms)
fc.save("ase.npz")
bands = band_structure(fc, path="auto")
print(bands.frequencies.shape, bands.execution)
```

The bridge works on a private copy, defaults to CPU and leaves the original
calculator, precision, device, results and constraints in place. The IFCs
and forces are **unconstrained**. A live digest identifies model tensors
(`sha256_kind="state_dict"`) before FP64 promotion. A file digest identifies
checkpoint bytes. Unsupported energy terms and ambiguous selections fail.
See `docs/ase.md` in the source archive for the supported layouts.

### Other environments

Run `mosaic backends` for adapter versions. MACE, NequIP and SevenNet pin
incompatible packages. Install them separately. Use CPython 3.12 for the
tested model profiles. The portable `graph` extra can share the NumPy,
ASE and matscipy versions used by these profiles and MatterSim.

| Model | Extra | Selection or prerequisite |
| --- | --- | --- |
| MACE, ScaleShiftMACE | `mace` | `--head` for multiple heads |
| NequIP, Allegro | `nequip`, `allegro` | Backend `nequip`, optional `--model-key` and `--species-map` |
| SevenNet | `sevennet` | `--modal` for multiple fidelities |
| CHGNet, MatterSim, PyG SchNet | `chgnet`, `mattersim`, `schnet` | Additive local energy |
| TACE, TECE | `tace` | TACE 0.2.0, backend `tace` for five-layer O(3), `tece` for SO(2) |
| Prophet | `prophet` | Runtime dependencies only. Also install the pinned source below |
| Custom programs | `graph`, `local` | See the graph, receiver and chain examples in the source archive |

For **MatterSim on Linux CPU**, start with a fresh environment and install
all three PyTorch packages from the same CPU index. A mixed CPU and CUDA
installation can pass `pip check` and still fail to import torchvision.

```sh
python3.12 -m venv matter-env
. matter-env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
python -m pip install 'mosaic-ifc[mattersim]'
python -m pip check
python -c 'import torch, torchvision, torchaudio'
```

For Prophet start a separate environment. Use the CPU PyTorch command
above if desired. Install the adapter prerequisites and the exact upstream
package together. Do not substitute the unrelated `prophet` distribution.

```sh
python -m pip install 'mosaic-ifc[prophet]' 'prophet-mlip @ https://github.com/kairosmaterial/prophet/archive/dcfdc0b143978652d573630f1d2a6ce09e0c610a.tar.gz#sha256=79296d5670bcdd23997cdefaa4b806fd571f2210ea2558c5d0acdcd28b30dfca'
python -m pip check
```

### Optional CUDA for saved tables

The CLI and Python API default to CPU. In a fresh environment with a compatible NVIDIA driver,
install CUDA-enabled PyTorch, NVRTC and cuSOLVER. For example, on the
qualified CUDA 12.8 stack with compute capability 12.0, run the following
with an available GPU.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0'
python -m pip install mosaic-ifc
mosaic bands demo.npz --device cuda:0 -o gpu.csv --json
mosaic bands demo.npz --device cuda:0 --fourier cpu -o host.csv --json
```

The second calculation builds Fourier matrices on CPU and solves on GPU.
Check `result.execution` for the selected route. `auto` can decline CUDA
before execution through order 96 and always selects CPU above it. Explicit
CUDA supports order up to 256, subject to workspace. An 84-atom table has
order 252 and needs explicit CUDA for a GPU solve. Refused explicit requests
fail. Execution errors propagate. Mesh FFTs stay on CPU.

Startup can outweigh GPU savings for a single command. For repeated
evaluations in one Python process, keep a table on device within
`with PreparedSpectrum(fc, device="cuda:0") as op:` from `mosaic.gpu` and call
`op.frequencies(q)`. Near Γ, FP64 roundoff can change the sign of
a nearly zero translational frequency. Differences above 2 MHz occurred in
stress tests. Compare signed squares and check the [residuals](docs/phonons.md)
before interpreting a small negative value.

## Stable interfaces for 1.x

Use the exports in `mosaic.__all__`, the documented methods of `Crystal`
and `IFCs`, and the documented model, band, phonon and Phonopy functions.
Existing command names, flags, units, signed frequencies, phase conventions,
`mosaic.ifc/1` archives and documented `mosaic.cli/1` fields are supported
through 1.x. Allow additional fields. Device selection heuristics, optimization
labels, private modules and human-readable messages can change.

See the [model and checkpoint guide](docs/models.md), [phonon conventions
and export](docs/phonons.md) and [terminal controls](tui/README.md).

## Machine-readable commands

Append `--json` to `devices`, `models list`, `models info`, `plan`, `build`, `bands` and
`phonons`. Read one UTF-8 object on stdout and diagnostics on stderr. The
fields are `schema` (`mosaic.cli/1`), `command`, `ok`, `result` and `error`.
Success exits 0 with a null error. Handled failures exit 2 with a null result
and an error containing `code`, `message` and `hint`. The model commands use
`invalid_argument` and the dispersion commands use `invalid_arguments`.
Request a CSV with `-o` for individual frequencies. JSON contains a summary.

Plans predict eligibility and `planned_engine`. Completed builds report
`actual_engine` and any `fallback_reason`. Check `result.execution` on analysis
commands for device, Fourier backend, eigensolver and batch. See
`docs/models.md`, `docs/phonons.md` and `examples/models_*.json` in the source
archive for field references and examples.

## Silicon tutorial

The source archive includes `examples/silicon.py`, `examples/silicon.ipynb`
and `examples/ase_existing_calculator.py`. CHGNet ships a trained 0.3.0 fit.
In a fresh shell at the unpacked source root, run the following commands.

```sh
python3.12 -m venv .venv-si
. .venv-si/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install 'mosaic-ifc[chgnet]' jupyterlab
python -m pip check
python examples/silicon.py
mosaic phonons si.ifc.npz --q .5 0 .5
```

Expect six frequencies at X, approximately 8.2052, 10.7838 and 12.4052 THz
in pairs. Run `jupyter lab examples/silicon.ipynb` with this kernel.

## Execution and validation

Scripts default to CPU and automatic engine selection. Use `--device auto`
or `device="auto"` to prefer CUDA when loading a model. The planner checks
the restored operators, graph, device and memory limits. Compatible private
fits can qualify. The build records the actual engine and any fallback
reason. Use `--json` for a structured response. See `mosaic build --help` for overrides.

Leave **Acceleration** on **auto** to use the optimizations below. Check
**Optimization** on the plan and again after building. Press **f** for
details, or use `--summary` on the command line. An ordinary build has
no extra optimization label.

- With one or more PyTorch CPU threads, eligible two-layer density MACE
  models can split angular and radial derivatives and group compatible
  sites. Dense cells can benefit from exact Cartesian sign symmetries.
  Eligible NequIP and SevenNet models can accumulate packed messages
  directly at receivers. MOSAIC keeps your thread settings. The
  [CPU selection notes](docs/models.md#cpu-selection) explain how to check
  which optimizations ran and how many threads the CPU library used.
- `--device cuda:0` selects the first visible GPU. Bare `cuda` binds the
  model to the current logical GPU at load time. The MACE and NequIP IFC
  kernels check the device, the actual NVRTC compiler and the driver.
  Use `--acceleration cuda` to require the original full lists. An ineligible request
  fails. Automatic selection can choose another engine and reports the
  reason in the summary and `fc.metadata["acceleration_fallback"]`.
  On eligible GPUs, the [automatic CUDA planner](docs/models.md#cuda-selection)
  can reuse exact MACE symmetries, split MACE bond derivatives or prepare
  NequIP or SevenNet receiver lists, including under explicit memory limits
  that admit the extra workspace. These choices keep the entire image table.
- `--acceleration off` disables the acceleration planner. Use
  `--engine auto --acceleration off` for ordinary engine selection,
  including eligible two-stage density MACE products.
- For small edits to a fixed model, `IFCCache`
  supports eligible MACE, NequIP and SevenNet layouts. Keep atom identities
  consistent. Archived IFCs retain the model digest and execution metadata.

### Which engine ran?

When you name MACE, NequIP or SevenNet in `mosaic.load_backend`, omitting
`engine` with `acceleration="off"` preserves the legacy `projected` default.
Passing `engine="auto"` explicitly still lets the ordinary planner choose.
When MOSAIC detects the family from the checkpoint, the default stays
`auto` even with acceleration off. A specified `row_batch` also retains
the named loader's legacy default unless you explicitly request
`acceleration="rows"`. For named MACE, `mace_fast=True` with no engine tries
the two-layer product engine with projected fallback.

For example, these calls used `mosaic.load_backend("mace", **options)` with
the MACE-OMAT checkpoint, expanded silicon and `device="cuda:0"`. The
engine can vary with the model, structure and device.

| `engine` | `acceleration` | Observed engine |
| --- | --- | --- |
| omitted or `"auto"` | `"auto"` | `gpu-mace` |
| omitted | `"off"` | `projected` |
| `"auto"` | `"off"` | `omat` |
| `"product"` | `"auto"` or `"off"` | `omat` |
| `"projected"` | `"off"` | `projected` |

On CPU, automatic selection for MACE-OMAT used `omat`. On CUDA,
NequIP-S on La₂IrPt selected `graph` with `row_engine="copies"` in
automatic mode and `gpu-nequip` with `acceleration="cuda"`.

### Validate a model

Check a new fit against independent derivatives of the native energy.
Inspect the reference size first because this can cost more than a build.

```bash
mosaic validate private.npz --checkpoint "$MODEL" --trust-checkpoint --plan-only --summary
mosaic validate private.npz --checkpoint "$MODEL" --trust-checkpoint --summary
```

IFC blocks are ordered energy Hessians in eV/Å² from site `i` in the
origin cell to site `j` at integer translation `R`. The default cell gauge
uses exp(+2πi q·R). Use `fc.modes(q, gauge="position")` for eigenvectors
including basis offsets. Preserve the cell, atom order, masses, model
digest, selected head or modality and software versions with each result.
Numerical agreement alone cannot establish the physical accuracy of a fit.

## Testing and citation

From the source root, run `python -m unittest tests.test_release_contract -v`
for an offline check or `python -m unittest discover -s tests -t . -v`
for the suite.
Tests for unavailable extras or external checkpoints skip. To include a
published model, set its checkpoint and test flag, for example
`MACE_CHECKPOINT` and `MOSAIC_TEST_MACE=1`. For the legacy NequIP round
trip, set `MOSAIC_TEST_LEGACY_NEQUIP` to a trusted 0.5 or 0.6 deployment
with H and O and `MOSAIC_TEST_LEGACY_NEQUIP_SHA256` to its independently
verified digest. Run the suite in that model's environment.
Build the wheel and source archive with `python -m build`
after installing `build`.

The previous [v0.7.6 downloads](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.6)
include platform wheels, source, validation results and checksums. The
[v0.7.1 research archive](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.1)
preserves the original derivations, benchmark protocols and reference data.

### Citation

[Seung-Bin Kwon](https://orcid.org/0009-0007-4870-3783) (2026).
[*MOSAIC* (v1.0.2)](https://github.com/brobingo10/MOSAIC).
[Citation metadata](CITATION.cff)

For development builds, cite the exact Git commit you used. Cite the underlying
potential and checkpoint separately and check their licenses. MOSAIC is
distributed under the [MIT license](LICENSE).
