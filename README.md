# MOSAIC v0.6.0 · MLIP compatibility

**Image-resolved harmonic force constants and phonons for periodic crystals**

MOSAIC differentiates a compatible trained energy model and retains the integer lattice translation of each ordered pair of atoms. One calculation produces a reusable table of Cartesian force constants (IFCs). You can then compute phonon frequencies, eigenvectors and meshes at arbitrary wave vectors with NumPy alone.

[Compatibility guide](COMPATIBILITY.md) · [Performance](PERFORMANCE.md) · [Release notes](RELEASE.md) · [Changelog](CHANGELOG.md) · [Research report](REPORT.md) · [Validation](validation/README.md) · [File format and mathematics](FORMAT.md)

Version **0.6.0** builds on [v0.5.1](https://github.com/brobingo10/MOSAIC/releases/tag/v0.5.1). MOSAIC now identifies checkpoints by content, restores compatible training formats and chooses a differentiation strategy for the model and crystal. A portable graph format lets models from incompatible native environments run together. Existing IFC archives still use the same solver.

The image labels matter even for a primitive cell with one atom. Moving that atom periodically translates the entire crystal and gives a zero Γ Hessian. Moving its different images independently reveals couplings that determine the dispersion away from Γ. MOSAIC tracks these images through the local energy updates. The production engines keep image labels explicit. Independent validation differentiates periodic repeated cells.

![Cu chain showing the image dependence of force constants and the Fourier response compared with native energy derivatives](validation/results/chain.png)

## Try the solver without a checkpoint

Use Python 3.11 or newer. The examples below use a POSIX shell and Python 3.12. Run them from the root of a checkout or the unpacked source distribution. The wheel contains the library and `mosaic` command. The source distribution also includes examples, tests and numerical reference data.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install .
mosaic --version
mosaic inspect examples/la.mace.ifc.npz
mosaic phonons examples/la.mace.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.nequip.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.sevennet.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.tace.ifc.npz --mesh 8 8 8 -o mesh.csv
python -m validation.replay_models --summary
python -m validation.extended_models replay --summary
python -m validation.summarize_compatibility
```

The four La₂IrPt examples use the same input [structure](examples/la.extxyz). A `--q` query prints fractional reciprocal coordinates followed by the twelve signed frequencies in THz. A negative frequency represents an imaginary mode. Choose a new filename for each output.

```python
from mosaic import IFCs, path

fc = IFCs.load("examples/la.mace.ifc.npz")
q = [0.0, 0.375, 0.3125]
print(fc.diagnostics())
H = fc.hessian(q)  # eV/Å²
D = fc.dynamical_matrix(q)  # THz²
nu, modes = fc.modes(q, gauge="position")  # THz, eigenvectors in columns
bands = fc.frequencies(path([[0, 0, 0], q], 40))
grid = fc.mesh_frequencies((8, 8, 8))
i, j, R, block = next(fc.iter_blocks())
```

All backends write [`mosaic.ifc/1`](FORMAT.md). The solver preserves the original positive Fourier sign, unwrapped input basis, atomic masses and conversion factor. It applies no acoustic sum-rule repair. Check forces and residuals before interpreting soft modes. The supplied structures include intentionally unrelaxed examples.

## Build IFCs with your own fit

### Detect a checkpoint

`mosaic identify` works before installing any MLIP package. It reads the file headers and a SHA-256 digest without deserializing the model. The filename extension is irrelevant. After installing the right native extra, use a small periodic structure for a first calculation.

```bash
mosaic identify "$MODEL_FILE"
mosaic describe --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256"
mosaic plan crystal.extxyz --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256"
mosaic validate crystal.extxyz --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256" --save checked.npz
```

**Model files can execute code.** Use an independently trusted digest, a [catalogued file](mosaic/checkpoints.py) or `--trust-checkpoint` for a file you trust. A mismatched digest always fails. The TACE pin is mandatory. Use `--checkpoint`, set `MOSAIC_CHECKPOINT`, or set a single family variable such as `MACE_CHECKPOINT`. The [compatibility guide](COMPATIBILITY.md) explains ambiguity, configuration and trust.

### Choose a backend and environment

Use a separate virtual environment for each native family. From the source tree run `python -m pip install '.[mace]'`, replacing `mace` with the extra you need. The [validation guide](validation/README.md) includes CPU installation instructions and sources of the tested weights.

| Extra | Inputs | Model selection |
|---|---|---|
| `mace` | MACE and ScaleShiftMACE modules, state with configuration, reconstructible native scripts | `--head` for multiple energy heads |
| `nequip` or `allegro` | NequIP GNN and local Allegro, eager packages, Lightning, unfrozen native scripts and resolved model configurations | `--model-key` for multiple models, `--species-map` for custom labels if needed |
| `sevennet` | Native SevenNet training configuration and weights, including supported accelerated layouts | `--modal` for multiple modalities |
| `chgnet` | Additive CHGNet models and training dictionaries with joint atom, bond and angle updates | Optional fitted AtomRef |
| `mattersim` | MatterSim M3Gnet and training files with model arguments and weights | Stored model, elemental scaling |
| `schnet` | Additive PyTorch Geometric SchNet with a periodic radius graph | Original neighbor cap enforced |
| `prophet` | Multi-radius Prophet, including its JSON header followed by PyTorch weights | Unfused local layers |
| `tace` | TECE attention models and the separately pinned TACE-OAM-L | `--convention native` or `legacy` for TACE builds. TECE has its own `tece` backend |
| `graph` | Local PyTorch programs, converted models, compatible TorchScript or torch.export | Embedded declaration or `--spec` |

Use the additional `weights` extra to read safetensors. The same checkpoint argument accepts [local model directories and sharded weight indexes](COMPATIBILITY.md#directories-and-sharded-weights). Bare weights need the original architecture, supplied with `template=` or `config=`. For a new family, [provide a local energy forward](COMPATIBILITY.md#local-pytorch-models) in PyTorch. It may return per-site contributions, a total, or their mean. See [two working examples](examples/graph_energy.py) and the [receiver interface](examples/receiver_energy.py).

### Convert a model for a shared runtime

A native checkpoint is converted to the required in-memory representation on load. For reuse outside its original environment, export a portable model on CPU. In this example add any relevant model selections, then use the digest printed by the converter in the graph environment.

```bash
mosaic convert-model portable.pt --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256" --check crystal.extxyz
mosaic build crystal.extxyz portable.npz --checkpoint portable.pt --sha256 "$PORTABLE_SHA256"
```

The converter checks the saved program's outputs, first derivatives and second directional derivatives. `--check` adds an image-by-image comparison with the native calculation. The exported file includes the selected energy branch, species mapping and provenance. [Details and restrictions](COMPATIBILITY.md#convert-once-and-reuse) include the supported operator sets and the separate trust check for reloading.

### Command line

These examples create small illustrative Si–C fits with synthetic energy targets. They require the source tree and the indicated backend environment. Substitute your own checkpoint and a single fully periodic ASE-readable structure when ready. Start with a small cell containing only elements covered by the fit. Each `trial-*` destination must be new.

**MACE**

```bash
python -m validation.fit_custom mace trial-mace
export MACE_CHECKPOINT=trial-mace/fit.model
mosaic describe --trust-checkpoint
mosaic plan trial-mace/heldout.extxyz --trust-checkpoint
mosaic validate trial-mace/heldout.extxyz --trust-checkpoint --plan-only
mosaic validate trial-mace/heldout.extxyz --trust-checkpoint --save verified.ifc.npz
mosaic phonons verified.ifc.npz --q 0 .375 .3125
mosaic build trial-mace/heldout.extxyz rebuilt.ifc.npz --trust-checkpoint
```

**NequIP** uses custom type names in this fit. This example supplies the mapping explicitly. Automatic loading can also recover it from this training configuration.

```bash
python -m validation.fit_custom nequip trial-nequip
mosaic validate trial-nequip/heldout.extxyz \
  --checkpoint trial-nequip/fit.nequip.zip --trust-checkpoint \
  --species-map '{"Si":"siliconSite","C":"carbonSite"}' --save nq.ifc.npz
```

**SevenNet**

```bash
python -m validation.fit_custom sevennet trial-sevennet
mosaic validate trial-sevennet/heldout.extxyz \
  --checkpoint trial-sevennet/fit.pth --trust-checkpoint --save sn.ifc.npz
```

- `describe` reports the model identity, file digest, supported elements, cutoff, layer count and readout. Use the same selections for every command.
- `plan` estimates support and padded output bytes and reports the selected engine. `build` computes the image derivatives in FP64. With no model or competing environment setting, `plan` retains the weight-free TACE shortcut.
- `validate` accepts a structure or saved IFC archive. It checks every image block against derivatives of the complete upstream energy. `--plan-only` reports reference sizes. Use `--method direct`, `--method skew` or the default automatic choice. Explicit `--repeats NX NY NZ` must resolve every image. `--save` writes only after success.
- Automatic loading uses `--engine auto`. Naming an original backend explicitly preserves its v0.5.1 defaults. Add `--engine auto` to use the new planner with that name.

### Python API

Run this in the SevenNet environment after creating `trial-sevennet` above.

```python
from ase.io import read
from mosaic import calculate, load_backend, plan, validate

atoms = read("trial-sevennet/heldout.extxyz")
model = load_backend(checkpoint="trial-sevennet/fit.pth", trust_checkpoint=True)
print(model.describe())
print(plan(atoms, model))
print(validate(atoms, model, plan_only=True))
fc = calculate(atoms, model)
report = validate(fc, model, save="checked.ifc.npz")
print(report["max_abs"]["image_blocks_eV_A2"])
```

Reuse the model across structures. `calculate`, `plan` and `validate` also accept a backend name and its load options. Python uses `head=`, `model_key=`, `species_map=` and `modal=` for the selections in the table. `calculate` accepts an ASE `Atoms` or a `mosaic.Crystal` and any adapter implementing `build(crystal) -> IFCs`.

For a live network, pass the native PyTorch module with its fitted weights. For example, continue the previous Python session with

```python
backend = load_backend(model=model.model)
snapshot = calculate(atoms, backend)
print(validate(snapshot, backend)["max_abs"])
```

MOSAIC copies live modules before changing the dtype, device or training mode. `sha256_kind="state_dict"` identifies their named tensors before promotion. Keep the non-tensor settings too. A file digest (`sha256_kind="file"`) identifies the original file bytes. For in-memory weights use `load_backend(checkpoint=module.state_dict(), template=module)`.

## Compatibility and precision

Provide a smooth, deterministic, finite-range sum of site energies in **eV and Å** with fixed atom types. The [architecture matrix](COMPATIBILITY.md#native-compatibility) lists native variants, reconstruction options, dependencies and exclusions. Inference-only binaries, global charge or electrostatic terms, evolving electronic or magnetic inputs and global attention generally need separate implementations.

- **Automatic differentiation** uses a shared finite graph for suitable small systems, grouped receiver projections for general updates, and specialized bond or field derivatives where their structural assumptions hold. Check `fc.metadata["engine"]` or `plan(atoms, model)`. See [engine choices](COMPATIBILITY.md#efficient-derivatives) and [the mathematics](FORMAT.md).
- **TACE** remains restricted to OAM-L. It can now be exported with the native convention. **TECE** uses the same dependency but a separate adapter for local SO(2) attention. For TACE the default `native` promotes the stored angular buffers to FP64. The `legacy` option regenerates 124 interaction Wigner-3j buffers and preserves the earlier scalar-promotion convention. The two results differ by up to 2.12 × 10⁻⁸ eV/Å² on La₂IrPt. Use `--convention legacy` to reproduce the [0.1 archive](examples/la.ifc.npz), [CSV](examples/la-path.csv) and [plot](examples/la-path.png). See [precision conventions](REPORT.md#precision-conventions).

FP64 promotion preserves the rounding of stored parameters and buffers. It cannot recover precision lost during training. Run backend operations serially within a Python process because they temporarily change the PyTorch default dtype. Lightning checkpoint loading may initialize NequIP's process-wide settings.

## MACE bond response

With an explicit MACE backend name, the v0.5.1 controls are still available. For the [MACE-OMAT-0-medium checkpoint](validation/README.md#mace-and-tace) with the default energy head, v0.5.1 can construct the same full FP64 table using bond derivatives. Install the MACE extra and set `MACE_CHECKPOINT` to the pinned file. Reuse a loaded backend for repeated structures.

```python
from ase.io import read
from mosaic import calculate, load_backend

backend = load_backend("mace", mace_fast=True, tile=64)
fc = calculate(read("examples/la.extxyz"), backend)
print(fc.metadata["mace_engine"], fc.metadata.get("mace_fallback"))
```

```bash
mosaic build examples/la.extxyz omat.npz --backend mace --mace-fast --tile 64
mosaic validate examples/la.extxyz --backend mace --mace-fast --repeats 1 1 11
```

Use `device="cuda"` or `--device cuda` on a compatible installation. CPU and CUDA use separate derivative implementations. Check [paired timings and memory](PERFORMANCE.md) before choosing a device. The speedup depends on the model, geometry, device and reference engine.

The switch is opt-in. The result records `mace_engine="omat"` when the specialization ran. Other supported files and heads, live modules, unqualified PyTorch versions and structures with isolated receivers use the ordinary builder. The result records `mace_engine="generic"` and a `mace_fallback` reason. A CPU `row_batch` supplied with the switch applies to that fallback only. CUDA rejects row batching. Checkpoint trust checks always apply. Invalid inputs and internal failures still raise errors. Keep the loaded network immutable. For inspecting an existing archive, `validate` checks its saved coefficients without rebuilding them.

See [derivation and limits](FORMAT.md#bond-derivatives-for-mace-omat) and [reproduction](validation/README.md#v051-mace-qualification).

## CPU batching and stored tables

Loading an existing IFC table automatically uses packed real matrix products for arbitrary-wave queries. All backends share this evaluator. The mesh FFT path is unchanged. See the [paired measurements and limitations](PERFORMANCE.md).

For MACE, NequIP and SevenNet you can batch local derivative rows on CPU. With the corresponding environment and a supported checkpoint, try

```bash
mosaic build examples/la.extxyz batched.npz --backend mace --tile 64 --row-batch 16
mosaic inspect batched.npz
```

```python
from mosaic import calculate, load_backend
from ase.io import read

backend = load_backend("mace", device="cpu", tile=64, row_batch=16)
fc = calculate(read("examples/la.extxyz"), backend)
```

`--row-batch` is also available on `validate`. It counts image sites. Each site has three Cartesian components. The implementation uses at most the smaller of this value and `tile`. Increase it only with enough memory. Omit the option to use the original scalar loop. A batch of one still evaluates three rows together. Some third-party operations lack a batched second derivative and can raise a PyTorch error. Disable batching in that case. TACE keeps its own construction kernel. For CUDA batching through the new engines see [engine choices](COMPATIBILITY.md#efficient-derivatives).

## Computational limits

- Use a nonsingular three-dimensional periodic cell. Coincident sites and neighbors within 10⁻⁸ Å of a cutoff are rejected. MACE, NequIP and SevenNet handle sites with no incoming edges. TACE and `LocalModel` require a neighbor at every site.
- The number of distinct input images increases with depth and coordination. Some local curvature paths grow quadratically in each receiver's image count. Lifted graphs and feature-space partials have different memory costs. `--tile` limits the number of image rows accumulated together. It does not cap total memory.
- `plan` excludes the model, saved activations, autograd graphs and temporary buffers. A live model needs room for its copy. The dense FP64 blocks in a saved table require `72 × n² × T` bytes before compression for `n` atoms and `T` translations. The padded grid used during construction can be larger. Poorly wrapped bases can inflate it considerably.
- Native repeated-cell validation can cost more than the IFC build. Inspect `validate --plan-only` before large runs. CUDA requires a compatible PyTorch installation. See the [paired benchmark results](PERFORMANCE.md) for the tested hardware, memory and startup costs.

## Numerical evidence

The [original offline records](validation/results/) include raw native derivatives for 37 reference sets. The table counts each resolved combination of model, selection and geometry once and shows the original v0.5.1 errors.

| Backend | Resolved cases | Ordered 3 × 3 blocks | Maximum absolute component error (eV/Å²) |
|---|---:|---:|---:|
| MACE | 9 | 4,619 | 1.99 × 10⁻¹³ |
| NequIP | 10 | 5,121 | 2.00 × 10⁻¹³ |
| SevenNet | 10 | 3,541 | 4.99 × 10⁻¹³ |
| TACE-OAM-L | 2 | 205 | 2.00 × 10⁻¹³ |

The [additional reference data](validation/results/compatibility/) cover 17 more cases with 56,169 ordered blocks. They include trained CHGNet, MatterSim, TECE and Prophet models, generated Allegro and SchNet networks and two custom PyTorch examples. Four further dense Si cases for NequIP and SevenNet contribute 151,288 blocks. Together the 52 resolved cases cover **220,943 ordered blocks**. The largest additional offline replay error was 4.72 × 10⁻¹² eV/Å². The CPU and CUDA qualification runs also checked 32 MACE variants and 27 exported programs on 47 cases per device. [Validation instructions](validation/README.md) distinguish native controls, baseline comparisons and portable checks.

The target is strictly below 10⁻⁸ eV/Å². These tests measure differentiation of the specified energy models at fixed geometries. They do not establish materials accuracy or phonon stability.

## Optional examples

With the `local` extra, `python -m examples.chain` runs a two-layer PyTorch demonstration. With `plots`, `python -m examples.plot` and `python -m validation.plot_response` write `la-path.png` and `chain.png` in the current directory. Use `-o` to select new output paths. The `phonopy` extra supports a one-way export.

```python
from mosaic import IFCs
from mosaic.phonopy import fold_to_phonopy

fc = IFCs.load("examples/la.mace.ifc.npz")
ph = fold_to_phonopy(fc, (2, 1, 4))
commensurate = ph.run_qpoints([[0.5, 0, 0.25]])
```

Folding preserves phases at waves where each component of `q * repeats` is integral. Keep the original archive for off-mesh calculations.

## License

MOSAIC is distributed under the [MIT license](LICENSE). Model weights are separate downloads subject to their respective licenses and citation requirements.
