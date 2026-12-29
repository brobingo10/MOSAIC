# MOSAIC

**Phonons from machine-learned interatomic potentials.** MOSAIC differentiates a
local energy model to build harmonic interatomic force constants (IFCs) for
periodic crystals. It retains each pair's lattice translation, so you can
evaluate new wave vectors, paths and meshes from one saved table.

[Silicon notebook](examples/silicon.ipynb) · [Model setup](#use-your-own-model) ·
[Release notes](CHANGELOG.md) · [Citation](#citation)

## Five-minute quickstart

Use this checkout or unpack a [source release](https://github.com/brobingo10/MOSAIC/releases).
Run these commands from the directory containing
`pyproject.toml`. Python 3.11+ and NumPy are enough for saved IFCs.
The examples use Python 3.12 and a POSIX shell.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
mosaic --version
mosaic example demo.npz
mosaic phonons demo.npz --q 0 .375 .3125
```

This candidate prints version `0.7.2rc1`. The CSV row contains three fractional
reciprocal coordinates and **12 frequencies** from about −0.4144 to 6.1914 THz.
Negative frequencies denote imaginary modes. The four-atom La₂IrPt
example is unrelaxed. Check forces before interpreting stability.

```bash
mosaic inspect demo.npz --summary
mosaic phonons demo.npz --q 0 0 0 --q 0 .375 .3125 --intervals 40 -o path.csv
mosaic phonons demo.npz --mesh 8 8 8 -o mesh.csv
```

The path contains 41 points and the mesh contains 512. Use new output
filenames on subsequent runs. In Python, the same table works offline.

```python
from mosaic import IFCs, path

fc = IFCs.load("demo.npz")
q = path([[0, 0, 0], [0, 0.375, 0.3125]], 40)
print(fc.frequencies(q).shape)  # (41, 12)
print(fc.mesh_frequencies((8, 8, 8)).shape)  # (512, 12)
```

## Silicon tutorial

In a fresh shell at the source root, install the CPU build of PyTorch and
CHGNet. Its Python package includes a trained 0.3.0 checkpoint. The
[short script](examples/silicon.py) verifies the digest and builds a
two-atom silicon cell. The [notebook](examples/silicon.ipynb) also plots
the dispersion and mesh distribution and records the versions and settings.

```bash
python3.12 -m venv .venv-si
. .venv-si/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install '.[chgnet,plots]' jupyterlab
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/silicon.py
mosaic phonons si.ifc.npz --q .5 0 .5
```

Expect six frequencies at X, approximately 8.2052, 10.7838 and 12.4052 THz
in pairs. Run `jupyter lab examples/silicon.ipynb`, select this environment's
kernel and choose **Restart Kernel and Run All Cells**.

## Use your own model

Run `mosaic identify FILE` to inspect a file without executing it and
`mosaic backends` to list extras, versions and selection flags.
Use a separate environment per family because dependency pins differ.
For example, follow the CPU setup above with `python -m pip install '.[mace]'`
in place of the CHGNet and notebook install. Add `weights` for safetensors.

| Model | Install extra | Selection |
| --- | --- | --- |
| MACE, ScaleShiftMACE | `mace` | `--head` for multiple heads |
| NequIP, Allegro | `nequip`, `allegro` respectively | Backend `nequip`, optional `--model-key` and `--species-map` |
| SevenNet | `sevennet` | `--modal` for multiple fidelities |
| CHGNet, MatterSim, PyG SchNet, Prophet | `chgnet`, `mattersim`, `schnet`, `prophet` respectively | Additive local energy |
| TACE, TECE | `tace` | Backend `tace` for five-layer O(3), `tece` for SO(2) |
| Custom programs | `graph` or `local` | [Graph](examples/graph_energy.py), [receiver](examples/receiver_energy.py), [local chain](examples/chain.py) |

**Loading a model can execute code.** Set `MODEL` to your local checkpoint
and `TRUSTED_SHA256` to its digest from an independently trusted source.
[Catalogued files](mosaic/checkpoints.py) can omit `--sha256`. MOSAIC
does not download weights. Supply one fully periodic ASE-readable frame,
a smooth finite-range energy in eV and coordinates in Å.

```bash
mosaic describe --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256"
mosaic plan cell.extxyz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
mosaic build cell.extxyz new.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
mosaic inspect new.npz --summary
```

Repeat any model selection flags on every command. Bare weights need the
matching architecture via `--config` or `--template`. For repeated builds
in Python, load the model once and leave it unchanged.

```python
import os
import mosaic

model = mosaic.load_backend(checkpoint=os.environ["MODEL"], sha256=os.environ["TRUSTED_SHA256"])
print(mosaic.execution_summary(mosaic.plan("cell.extxyz", model)))
fc = mosaic.calculate("cell.extxyz", model)
print(mosaic.execution_summary(fc))
print(fc.metadata["engine"])
print(fc.diagnostics())
fc.save("python.ifc.npz")
```

## Execution and validation

CPU and automatic engine selection are the defaults. The planner checks
the restored operators, graph, device and memory limits. Compatible private
fits can qualify. The build records the actual engine and any fallback
reason. Omit `--summary` for JSON. See `mosaic build --help` for overrides.

- `--device cuda:0` selects the first visible GPU. The specialized full-list
  kernels require compute capability 12.0 and PyTorch 2.10.0 with CUDA 12.8.
  Use `--acceleration cuda` to require that path. An ineligible request
  fails. Automatic selection can choose another engine and reports the
  reason in the summary and `fc.metadata["acceleration_fallback"]`.
- `--acceleration off` disables the acceleration planner. Use
  `--engine auto --acceleration off` for ordinary engine selection,
  including eligible two-stage density MACE products.
- For small edits to a fixed model, [IFCCache](mosaic/incremental/cache.py)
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
mosaic validate new.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --plan-only --summary
mosaic validate new.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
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

The [v0.7.1 release downloads](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.1)
include checksums, verification results and a separate research archive
with the original derivations, benchmark protocols and reference data.

### Citation

[Seung-Bin Kwon](https://orcid.org/0009-0007-4870-3783) (2026).
[*MOSAIC* (v0.7.1)](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.1).
[Citation metadata](CITATION.cff)

For development builds, cite the exact Git commit you used. Cite the underlying
potential and checkpoint separately and check their licenses. MOSAIC is
distributed under the [MIT license](LICENSE).
