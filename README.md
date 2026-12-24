# MOSAIC v0.5.1

**Image-resolved harmonic force constants and phonons for periodic crystals**

MOSAIC differentiates a compatible trained energy model and retains the integer lattice translation of each ordered pair of atoms. One calculation produces a reusable table of Cartesian force constants (IFCs). You can then compute phonon frequencies, eigenvectors and meshes at arbitrary wave vectors with NumPy alone.

[MACE acceleration](#mace-bond-response) · [Release notes](RELEASE.md) · [Changelog](CHANGELOG.md) · [Research report](REPORT.md) · [Validation](validation/README.md) · [File format and mathematics](FORMAT.md)

The image labels matter even for a primitive cell with one atom. Moving that atom periodically translates the entire crystal and gives a zero Γ Hessian. Moving its different images independently reveals couplings that determine the dispersion away from Γ. MOSAIC tracks these images through the local energy updates. Only the independent validation uses repeated cells.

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

All four backends write [`mosaic.ifc/1`](FORMAT.md). The solver preserves the original positive Fourier sign, unwrapped input basis, atomic masses and conversion factor. It applies no acoustic sum-rule repair. Check forces and residuals before interpreting soft modes. The supplied structures include intentionally unrelaxed examples.

## Build IFCs with your own fit

### Choose a backend and environment

Use **a separate virtual environment per trained backend**. Their native libraries require different versions of e3nn, NumPy or matscipy. For each backend, start a new shell, create and activate a fresh virtual environment as above using a distinct directory, then run the corresponding install command from this source tree. The tested Python version is 3.12. The [validation guide](validation/README.md) gives CPU installation instructions and links to the published weights.

| Backend | Install one per environment | Compatible training output | Selection |
|---|---|---|---|
| MACE | `python -m pip install '.[mace]'` | Native `MACE` or `ScaleShiftMACE`, normally `.model` | `--head` for multiple energy heads |
| NequIP | `python -m pip install '.[nequip]'` | [Eager `.nequip.zip` or reconstructible Lightning `.ckpt`](https://nequip.readthedocs.io/en/latest/api/save_model.html) | `--model-key` for multiple models, `--species-map` for custom types |
| SevenNet | `python -m pip install '.[sevennet]'` | [SevenNet](https://github.com/MDIL-SNU/SevenNet) training configuration and weights, normally `.pth` | `--modal` for multiple modalities |
| TACE | `python -m pip install '.[tace]'` | Pinned [TACE-OAM-L.pt](https://huggingface.co/xvzemin/tace-foundations/resolve/main/TACE-OAM-L.pt) only | `--convention native` or `legacy` for `build` |

**Checkpoint files can execute code.** Only load files from a trusted source. Use `--sha256 HEX` with an independently trusted SHA-256 or explicitly authorize your own file with `--trust-checkpoint`. A mismatched pin fails even if the trust flag is set. The built-in file digests cover MACE-OMAT-0-medium, the three NequIP-OAM 0.1 packages, the four checkpoints bundled with sevenn 0.13.0 and TACE-OAM-L. See the [model identifiers](REPORT.md#5-reproducibility-and-limits). The same architecture checks apply to personal files. TACE has no trust override.

MOSAIC loads local files. `--checkpoint` takes precedence over `MACE_CHECKPOINT`, `NEQUIP_CHECKPOINT`, `SEVENNET_CHECKPOINT` or `TACE_CHECKPOINT`. A training checkpoint may still rely on its original Python dependencies, base model or packaged code.

### Command line

These examples create small illustrative Si–C fits with synthetic energy targets. They require the source tree and the indicated backend environment. Substitute your own checkpoint and a single fully periodic ASE-readable structure when ready. Start with a small cell containing only elements covered by the fit. Each `trial-*` destination must be new.

**MACE**

```bash
python -m validation.fit_custom mace trial-mace
export MACE_CHECKPOINT=trial-mace/fit.model
mosaic describe --backend mace --trust-checkpoint
mosaic plan trial-mace/heldout.extxyz --backend mace --trust-checkpoint
mosaic validate trial-mace/heldout.extxyz --backend mace --trust-checkpoint --plan-only
mosaic validate trial-mace/heldout.extxyz --backend mace --trust-checkpoint --save verified.ifc.npz
mosaic phonons verified.ifc.npz --q 0 .375 .3125
mosaic build trial-mace/heldout.extxyz rebuilt.ifc.npz --backend mace --trust-checkpoint
```

**NequIP** uses custom type names in this fit. Omit `--species-map` when the model's type names already match the chemical symbols.

```bash
python -m validation.fit_custom nequip trial-nequip
mosaic validate trial-nequip/heldout.extxyz --backend nequip \
  --checkpoint trial-nequip/fit.nequip.zip --trust-checkpoint \
  --species-map '{"Si":"siliconSite","C":"carbonSite"}' --save nq.ifc.npz
```

**SevenNet**

```bash
python -m validation.fit_custom sevennet trial-sevennet
mosaic validate trial-sevennet/heldout.extxyz --backend sevennet \
  --checkpoint trial-sevennet/fit.pth --trust-checkpoint --save sn.ifc.npz
```

- `describe` reports the model identity, file digest, supported elements, cutoff, layer count and readout. Use the same selections for every command.
- `plan` estimates support and padded output bytes. `build` computes the primitive-cell image derivatives in FP64. Both default to TACE for compatibility, so specify `--backend`.
- `validate` accepts a structure or saved IFC archive. It checks every image block against derivatives of the complete upstream energy. `--plan-only` reports reference sizes. Use `--method direct`, `--method skew` or the default automatic choice. Explicit `--repeats NX NY NZ` must resolve every image. `--save` writes only after success.
- `describe` and `validate` support MACE, NequIP and SevenNet. The [published-model tests](validation/README.md) also cover TACE.

### Python API

Run this in the SevenNet environment after creating `trial-sevennet` above.

```python
from ase.io import read
from mosaic import calculate, load_backend, plan, validate

atoms = read("trial-sevennet/heldout.extxyz")
model = load_backend("sevennet", "trial-sevennet/fit.pth", trust_checkpoint=True)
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
backend = load_backend("sevennet", model=model.model)
snapshot = calculate(atoms, backend)
print(validate(snapshot, backend)["max_abs"])
```

The live input can be a local MACE module, a NequIP `GraphModel` or `ModuleDict`, or a native e3nn SevenNet `AtomGraphSequential`. A bare state dictionary requires reconstruction of the original architecture first. MOSAIC makes a private copy before changing the dtype, device or training mode. The archive identifies the named tensors before promotion with `sha256_kind="state_dict"`. Keep the configuration too. A file digest (`sha256_kind="file"`) identifies the original file bytes.

## Compatibility and precision

Provide a smooth, deterministic, finite-range sum of site energies in **eV and Å** with fixed atom types. Inference-only compiled exports, global electrostatics, additional electronic or magnetic inputs and other energy architectures require separate support.

- **MACE** uses native e3nn real agnostic interactions, including residual, density, attention-residual and nonlinear-residual variants. It supports radial transforms, equivariant products, linear and nonlinear energy readouts, optional pair repulsion and scale/shift. Fused operators and extra input embeddings are outside this implementation.
- **NequIP** uses local NequIP GNN layers with fixed type embeddings, spherical harmonics, Bessel encoding, equivariant convolutions, scalar readout, optional type scaling and optional ZBL. Ordered per-type cutoffs are supported. Allegro and extra graph conditioning are outside this implementation.
- **SevenNet** uses native E(3) gated interactions, linear or fully connected readouts, global, species or modality rescaling and a fixed modality throughout the network. For compatible accelerated checkpoints, the loader uses SevenNet's e3nn conversion and checks each fitted parameter. The derivative path uses native e3nn operations.
- **TACE** remains restricted to OAM-L. The default `native` promotes the stored angular buffers to FP64. The `legacy` option regenerates 124 interaction Wigner-3j buffers and preserves the earlier scalar-promotion convention. The two results differ by up to 2.12 × 10⁻⁸ eV/Å² on La₂IrPt. Use `--convention legacy` to reproduce the [0.1 archive](examples/la.ifc.npz), [CSV](examples/la-path.csv) and [plot](examples/la-path.png). See [precision conventions](REPORT.md#precision-conventions).

FP64 promotion preserves the rounding of stored parameters and buffers. It cannot recover precision lost during training. Run backend operations serially within a Python process because they temporarily change the PyTorch default dtype. Lightning checkpoint loading may initialize NequIP's process-wide settings.

## MACE bond response

For the [MACE-OMAT-0-medium checkpoint](validation/README.md#mace-and-tace) with the default energy head, v0.5.1 can construct the same full FP64 table using bond derivatives. Install the MACE extra and set `MACE_CHECKPOINT` to the pinned file. Reuse a loaded backend for repeated structures.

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

## CPU acceleration in v0.5.0

Loading an existing IFC table automatically uses packed real matrix products for arbitrary-wave queries. All four backends share this evaluator. The mesh FFT path is unchanged. See the [paired measurements and limitations](PERFORMANCE.md).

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

`--row-batch` is also available on `validate`. It counts image sites. Each site has three Cartesian components. The implementation uses at most the smaller of this value and `tile`. Increase it only with enough memory. Omit the option to use the original scalar loop. A batch of one still evaluates three rows together. Some third-party operations lack a batched second derivative and can raise a PyTorch error. Disable batching in that case. TACE keeps its own construction kernel. CPU batching is unavailable on CUDA.

## Computational limits

- Use a nonsingular three-dimensional periodic cell. Coincident sites and neighbors within 10⁻⁸ Å of a cutoff are rejected. MACE, NequIP and SevenNet handle sites with no incoming edges. TACE and `LocalModel` require a neighbor at every site.
- The number of distinct input images increases with depth and coordination. The local curvature work grows quadratically in each receiver's image count. `--tile` limits the number of image rows accumulated together. It does not cap total memory.
- `plan` excludes the model, saved activations, autograd graphs and temporary buffers. A live model needs room for its copy. The dense FP64 blocks in a saved table require `72 × n² × T` bytes before compression for `n` atoms and `T` translations. The padded grid used during construction can be larger. Poorly wrapped bases can inflate it considerably.
- Native repeated-cell validation can cost more than the IFC build. Inspect `validate --plan-only` before large runs. CUDA requires a compatible PyTorch installation. The v0.5.1 CUDA measurements cover only the specified MACE fixtures and hardware.

## Numerical evidence

The [offline records](validation/results/) include raw native derivatives for 37 reference sets. The table counts each resolved combination of model, selection and geometry once.

| Backend | Resolved cases | Ordered 3 × 3 blocks | Maximum absolute component error (eV/Å²) |
|---|---:|---:|---:|
| MACE | 9 | 4,619 | 1.99 × 10⁻¹³ |
| NequIP | 10 | 5,121 | 2.00 × 10⁻¹³ |
| SevenNet | 10 | 3,541 | 4.99 × 10⁻¹³ |
| TACE-OAM-L | 2 | 205 | 2.00 × 10⁻¹³ |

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
