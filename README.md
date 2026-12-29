# MOSAIC

Build image-resolved harmonic force constants (IFCs) from a periodic local
energy model, then reuse the saved table for phonons at new wave vectors.
The **mosaic-ifc** distribution provides the Python package, the **mosaic**
command and the **mosaic-tui** terminal interface. The reader needs Python
3.11+ and NumPy. No model, ASE, PyTorch or GPU is needed to try the example.

## Install and open the terminal

Try the included La₂IrPt example in a fresh environment. The `bands,plots`
extras enable automatic labels and SVG or PDF output.

```sh
MOSAIC_SOURCE="git+https://github.com/brobingo10/MOSAIC.git@v0.7.2"
python3.12 -m venv reader
. reader/bin/activate
python -m pip install "mosaic-ifc[bands,plots] @ ${MOSAIC_SOURCE}"
mosaic tui --example
```

Press **Enter** on **Calculate bands**, then **f** to find the files and
**q** to quit. Run `mosaic tui fc.npz` to open a saved file. The equivalent
`mosaic-tui` command and `python -m mosaic tui` use the same environment.
Even `reader/bin/mosaic-tui` works without activation. To select a different
installation explicitly, use **e**, `--python` or `--mosaic`.

![MOSAIC in Kitty showing the example dispersion, seven segments and three jumps](docs/terminal.png)

Kitty can display the figure inline. Other terminals show signed frequencies
and paths to the saved files. Press **s** to browse samples and **g** to jump to
a row. Press **p** to edit the band path and reuse the same IFC file.

Linux x86-64 and ARM64 installs include the executable in both the Git
checkout and the platform wheel. They require no Rust compiler or first-run
download. Other POSIX source builds use Cargo. Native Windows has only the
Python API and CLI. See the [terminal guide](tui/README.md).

For the base reader and terminal with manual paths, single q points and
meshes, install without extras.

```sh
python -m pip install 'git+https://github.com/brobingo10/MOSAIC.git@v0.7.2'
```

You can also install from a local checkout with
`python -m pip install '.[bands,plots]'` or download a
[release wheel](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.2).
For the optional profiles below, keep `MOSAIC_SOURCE` set to the Git URL above
or set it to a local wheel URL such as `file:///path/to/package.whl`.

## First frequencies and dispersion

Use new filenames on every run. These four commands work with the base install.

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

To export a labeled dispersion from the same table, add two extras. Choose
a `.pdf` or `.svg` filename. No display is required.

```sh
python -m pip install "mosaic-ifc[bands,plots] @ ${MOSAIC_SOURCE}"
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

Start a separate environment for each family. The following CPU workflow
uses a **local** catalogued MACE-OMAT-0-medium file in `my-potentials/`.
MOSAIC never downloads weights. Supply a single, fully periodic ASE-readable
structure in Å. Here we reuse the geometry from the previous example.
The source archive also contains `examples/la.extxyz`.

```sh
python3.12 -m venv mace-env
. mace-env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install "mosaic-ifc[mace,bands] @ ${MOSAIC_SOURCE}"
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MOSAIC_MODEL_DIR="$PWD/my-potentials"
mosaic models list --json
mosaic models info mace-omat-0-medium --json
python -c 'from mosaic import IFCs; IFCs.load("demo.npz").crystal.to_ase().write("cell.extxyz")'
mosaic plan cell.extxyz --model mace-omat-0-medium --json
mosaic build cell.extxyz fc.npz --model mace-omat-0-medium --json
mosaic bands fc.npz --path auto --device cpu -o calculated.csv --json
. reader/bin/activate
mosaic phonons fc.npz --q 0 .375 .3125 --json
```

Only plan and build need the model here. Inventory scans local files without
deserializing them. A filename or scanned digest cannot authorize loading.
A catalog pin identifies a supported checkpoint. **Loading can execute code.**
For a private fit use a digest from an independently trusted source. Set
`MODEL` to its path and `TRUSTED_SHA256` to that full digest.

```sh
. mace-env/bin/activate
mosaic identify "$MODEL"
mosaic plan cell.extxyz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
mosaic build cell.extxyz private.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
mosaic inspect private.npz --summary
```

Use the environment for your fit and repeat selection flags on every
command. Bare weights need a matching architecture via `--config` or
a separately authorized `--template`. Add `weights` for safetensors.
In Python, reuse the loaded backend unchanged.

```python
import os
import mosaic

model = mosaic.load_backend(checkpoint=os.environ["MODEL"], sha256=os.environ["TRUSTED_SHA256"])
print(mosaic.execution_summary(mosaic.plan("cell.extxyz", model)))
fc = mosaic.calculate("cell.extxyz", model)
print(fc.metadata["engine"], fc.diagnostics())
fc.save("python.ifc.npz")
```

### Existing ASE calculator

For supported native MACE, NequIP, SevenNet and CHGNet calculators, use
the live model attached to a fully periodic `atoms` object. Install the
family and `bands` extras in the calculator's environment.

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
tested model profiles.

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
python -m pip install "mosaic-ifc[mattersim] @ ${MOSAIC_SOURCE}"
python -m pip check
python -c 'import torch, torchvision, torchaudio'
```

For Prophet start a separate environment. Use the CPU PyTorch command
above if desired. Install the adapter prerequisites and the exact upstream
package together. Do not substitute the unrelated `prophet` distribution.

```sh
python -m pip install "mosaic-ifc[prophet] @ ${MOSAIC_SOURCE}" 'prophet-mlip @ https://github.com/kairosmaterial/prophet/archive/dcfdc0b143978652d573630f1d2a6ce09e0c610a.tar.gz#sha256=79296d5670bcdd23997cdefaa4b806fd571f2210ea2558c5d0acdcd28b30dfca'
python -m pip check
```

### Optional CUDA for saved tables

CPU is the default. In a fresh environment with a compatible NVIDIA driver,
install CUDA-enabled PyTorch, NVRTC and cuSOLVER. For example, on the
qualified CUDA 12.8 stack with compute capability 12.0, run the following
with an available GPU.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0'
python -m pip install "mosaic-ifc[bands] @ ${MOSAIC_SOURCE}"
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
`op.frequencies(q)`. Very soft frequencies are sensitive to rounding. Check
signed squares near zero when comparing solvers.

## Machine-readable commands

Append `--json` to `models list`, `models info`, `plan`, `build`, `bands` and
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
python -m pip install '.[chgnet,plots]' jupyterlab
python -m pip check
python examples/silicon.py
mosaic phonons si.ifc.npz --q .5 0 .5
```

Expect six frequencies at X, approximately 8.2052, 10.7838 and 12.4052 THz
in pairs. Run `jupyter lab examples/silicon.ipynb` with this kernel.

## Execution and validation

CPU and automatic engine selection are the defaults. The planner checks
the restored operators, graph, device and memory limits. Compatible private
fits can qualify. The build records the actual engine and any fallback
reason. Use `--json` for a structured response. See `mosaic build --help` for overrides.

- `--device cuda:0` selects the first visible GPU. The specialized full-list
  kernels require compute capability 12.0 and PyTorch 2.10.0 with CUDA 12.8.
  Use `--acceleration cuda` to require that path. An ineligible request
  fails. Automatic selection can choose another engine and reports the
  reason in the summary and `fc.metadata["acceleration_fallback"]`.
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
the named loader's legacy default. For named MACE, `mace_fast=True` with
no engine tries OMAT with projected fallback.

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
mosaic validate private.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --plan-only --summary
mosaic validate private.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
```

IFC blocks are ordered energy Hessians in eV/Å² from site `i` in the
origin cell to site `j` at integer translation `R`. The default cell gauge
uses exp(+2πi q·R). Use `fc.modes(q, gauge="position")` for eigenvectors
including basis offsets. Preserve the cell, atom order, masses, model
digest, selected head or modality and software versions with each result.
Numerical agreement alone cannot establish the physical accuracy of a fit.

## Testing and citation

From the source root run `python -m unittest discover -s tests -v`.
Tests for unavailable extras or external checkpoints skip. To include a
published model, set its checkpoint and test flag, for example
`MACE_CHECKPOINT` and `MOSAIC_TEST_MACE=1`. Run the suite in that model's
environment. Build the wheel and source archive with `python -m build`
after installing `build`.

The [v0.7.2 downloads](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.2)
include platform wheels, source, validation results and checksums. The
[v0.7.1 research archive](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.1)
preserves the original derivations, benchmark protocols and reference data.

### Citation

[Seung-Bin Kwon](https://orcid.org/0009-0007-4870-3783) (2026).
[*MOSAIC* (v0.7.2)](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.2).
[Citation metadata](CITATION.cff)

For development builds, cite the exact Git commit you used. Cite the underlying
potential and checkpoint separately and check their licenses. MOSAIC is
distributed under the [MIT license](LICENSE).
