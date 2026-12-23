# MOSAIC 0.4 · Image-resolved harmonic force constants

MOSAIC builds second-order interatomic force constants (IFCs) for a periodic crystal. Each Cartesian block keeps its **ordered atom pair and integer lattice translation**. The same table supplies arbitrary-wave-vector phonons, complex eigenvectors and meshes without rerunning the model. MACE, NequIP and SevenNet accept [your own compatible trained weights](#calculate-ifcs-with-your-own-weights). TACE remains pinned to OAM-L. All four adapters write the original `mosaic.ifc/1` format.

[Research report](REPORT.md) · [Validation and reproduction](validation/README.md) · [File format and mathematics](FORMAT.md)

| Trained backend | Example output for La₂IrPt | Largest absolute error in a fully resolved block |
|---|---|---:|
| MACE-OMAT-0-medium | [31 translations](examples/la.mace.ifc.npz) | 1.99 × 10⁻¹³ eV/Å² |
| SevenNet-0 (July 2024) | [73 translations](examples/la.sevennet.ifc.npz) | 1.97 × 10⁻¹³ eV/Å² |
| TACE-OAM-L | [73 translations](examples/la.tace.ifc.npz) | 2.00 × 10⁻¹³ eV/Å² |
| NequIP-OAM-S | [31 translations](validation/results/nequip-s-la.ifc.npz) | 1.29 × 10⁻¹³ eV/Å² |
| NequIP-OAM-M | [59 translations](validation/results/nequip-m-la.ifc.npz) | 6.93 × 10⁻¹⁴ eV/Å² |
| NequIP-OAM-L | [87 translations](examples/la.nequip.ifc.npz) | 2.00 × 10⁻¹³ eV/Å² |

The errors compare against separate FP64 derivatives of each model's native total energy. The [numerical records](validation/results/) include the reference rows. The models describe different energy surfaces. This check establishes derivative accuracy for the tested structures.

## Try the solver with NumPy

Run from this directory using Python 3.11 or newer. The examples and replay need no checkpoints.

```bash
python -m pip install .
mosaic inspect examples/la.mace.ifc.npz
mosaic phonons examples/la.mace.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.nequip.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.sevennet.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.tace.ifc.npz --mesh 8 8 8 -o mesh.csv
python -m validation.replay_models
```

```python
from mosaic import IFCs, path

fc = IFCs.load("examples/la.mace.ifc.npz")
q = [0.0, 0.375, 0.3125]
print(fc.diagnostics())
H = fc.hessian(q)                          # eV/Å²
D = fc.dynamical_matrix(q)                 # THz²
nu, modes = fc.modes(q, gauge="position")  # THz, eigenvectors in columns
bands = fc.frequencies(path([[0, 0, 0], q], 40))
grid = fc.mesh_frequencies((8, 8, 8))
i, j, R, block = next(fc.iter_blocks())
```

## Calculate IFCs with your own weights

Use a separate Python environment for each trained backend. The native packages need different versions of e3nn, NumPy or matscipy. The solver can read every output from a NumPy-only environment.

| Backend | Install from the calculator root | Accepted training output | Selection |
|---|---|---|---|
| MACE | `python -m pip install '.[mace]'` | Local `MACE` or `ScaleShiftMACE` module, normally a `.model` file | `--head` for multiple heads |
| NequIP | `python -m pip install '.[nequip]'` | [Eager package or Lightning checkpoint](https://nequip.readthedocs.io/en/latest/api/save_model.html), `.nequip.zip` or `.ckpt` | `--model-key` for multiple models, `--species-map` for custom types |
| SevenNet | `python -m pip install '.[sevennet]'` | [SevenNet](https://github.com/MDIL-SNU/SevenNet) training checkpoint with configuration and weights, normally `.pth` | `--modal` for multiple modalities |
| TACE | `python -m pip install '.[tace]'` | Pinned [TACE-OAM-L.pt](https://huggingface.co/xvzemin/tace-foundations/resolve/main/TACE-OAM-L.pt) only | `--convention native` or `legacy` |
| Small PyTorch functions | `python -m pip install '.[local]'` | [One-hop receiver example](examples/chain.py) | Python API |
| Phonopy | `python -m pip install '.[phonopy]'` | Any saved IFC table | Python API |

**Checkpoint files can execute code.** Only load files you trust. Authorize a personal file with `--trust-checkpoint` or provide an expected digest from a trusted source via `--sha256 HEX`. A mismatching pin always fails before model loading. The calculator checks the architecture even for recognized files. It never downloads weights. File paths override `MACE_CHECKPOINT`, `NEQUIP_CHECKPOINT`, `SEVENNET_CHECKPOINT` and `TACE_CHECKPOINT`.

### CLI

Start with one small, fully periodic structure containing elements covered by the fit. The commands below use a single-head model. Give each output a new filename.

```bash
export MACE_CHECKPOINT=/path/to/my-fit.model
mosaic describe --backend mace --trust-checkpoint
mosaic plan cell.extxyz --backend mace --trust-checkpoint
mosaic validate cell.extxyz --backend mace --trust-checkpoint --plan-only
mosaic validate cell.extxyz --backend mace --trust-checkpoint --save verified.ifc.npz
mosaic phonons verified.ifc.npz --q 0 .375 .3125
mosaic build another.extxyz another.ifc.npz --backend mace --trust-checkpoint
```

For NequIP and SevenNet, use the same commands in the corresponding environment.

```bash
mosaic validate cell.extxyz --backend nequip --checkpoint my-fit.nequip.zip --trust-checkpoint --save nq.npz
mosaic validate cell.extxyz --backend sevennet --checkpoint my-fit.pth --trust-checkpoint --save sn.npz
```

- `describe` reports the inspected model, digest, types, cutoff, interaction count and readouts. Use the same selections for every command. A model requiring a selection reports its available choices.
- `plan` counts edges, reached input images, ordered coordinate pairs and padded output bytes. These estimates exclude model and autograd memory. The default backend for `plan` and `build` remains TACE.
- `build` differentiates primitive-cell receiver updates in FP64. Only the validation path uses repeated cells. `--tile` controls image rows accumulated together. CPU is the default and the tested device. A suitable PyTorch installation also accepts `--device cuda:0`.
- `validate` checks all image labels against full derivatives of the upstream energy. Supply a structure to build anew, or a saved IFC `.npz` to check an existing table. Use `--plan-only` to estimate reference size, `--method direct` or `--method skew` to override automatic selection, or `--repeats NX NY NZ` to specify a direct repeat. An aliasing repeat fails. `--save` writes IFCs only after a successful comparison. The [validation guide](validation/README.md) describes the absolute tolerances.

For a self-contained exercise, `python -m validation.fit_custom nequip trial` fits a small model and tests both NequIP file formats. This fixture uses nonchemical type names. To rerun the check, pass the chemical-symbol-to-model-type map explicitly.

```bash
mosaic validate trial/heldout.extxyz --backend nequip --checkpoint trial/fit.ckpt \
  --species-map '{"Si":"siliconSite","C":"carbonSite"}' --trust-checkpoint
```

### Python

```python
from ase.io import read
from mosaic import calculate, load_backend, plan, validate

atoms = read("cell.extxyz")
model = load_backend("sevennet", "my-fit.pth", trust_checkpoint=True)
print(model.describe())
print(plan(atoms, model))
print(validate(atoms, model, plan_only=True))
fc = calculate(atoms, model)
report = validate(fc, model, save="checked.ifc.npz")
print(report["max_abs"]["image_blocks_eV_A2"])
```

Reuse the loaded model across structures. The same options work in `calculate(atoms, "mace", checkpoint=..., head="myHead", sha256=...)`, `plan` and `validate`. Use `modal="PBE"` for that SevenNet modality or `model_key=...` and `species_map={"Si": "siliconSite", "C": "carbonSite"}` for a NequIP model as needed. `calculate` also accepts a `mosaic.Crystal` and any object implementing `build(crystal) -> IFCs`. The input site order, unwrapped coordinates, lattice and masses are preserved.

### Already loaded models

Pass a native module as `model=` to reuse your training code's architecture and weights. Use a local MACE module, a NequIP `GraphModel` (or a `ModuleDict` with `model_key=`), or a native e3nn SevenNet `AtomGraphSequential`. MOSAIC copies the module before changing training mode, dtype or device. This requires memory for a second copy. The file trust flags apply only to paths.

```python
# net is your native model, reconstructed with the original training configuration.
net.load_state_dict(fitted_state, strict=True)
backend = load_backend("mace", model=net)
fc = calculate(atoms, backend)
print(validate(fc, backend)["max_abs"])
```

For these snapshots `sha256_kind="state_dict"` identifies the named tensors before promotion. Keep the training configuration too, since tensor data alone do not describe the energy function. For a file `sha256_kind="file"` identifies the file bytes. The two kinds of identifier are distinct.

### Compatibility and precision

Provide a smooth, local, deterministic potential trained in **eV and Å** with a sum of atomic energies. A bare tensor dictionary cannot establish the architecture. Export the native model with its configuration or load it into the matching module first. Compiled inference-only exports, global electrostatics, extra electronic or magnetic variables and unrelated architectures require separate support.

* MACE uses native e3nn real agnostic interactions including residual, density, attention-residual and nonlinear-residual variants. It evaluates the radial transform, equivariant products, linear or nonlinear energy readouts, optional repulsion and scale/shift. Choose a named head for multi-head models. Fused operators and additional input embeddings are outside this path.
* NequIP uses local NequIP GNN layers with fixed type embeddings, a spherical harmonic and Bessel basis, equivariant convolutions, scalar readout, optional type scaling and optional ZBL. Ordered type-dependent cutoffs are supported. Use the original package or a reconstructible Lightning checkpoint. A fine-tuning checkpoint can require its original package and Python dependencies. An eager package is preferable for portability. Allegro and models conditioned on additional graph fields are outside this path.
* SevenNet uses the native E(3) model, gated interactions, linear or fully connected energy readout, global, species or modality rescaling and the selected modality throughout the network. For accelerated training checkpoints the loader uses SevenNet's e3nn conversion and checks each fitted tensor. The [study](REPORT.md) includes FlashTP-trained Omni weights. The derivative calculation runs native e3nn operations.
* TACE remains pinned. The default promotes stored angular buffers to FP64. Use `--convention legacy` to reproduce the [0.1 archive](examples/la.ifc.npz), [CSV](examples/la-path.csv) and [plot](examples/la-path.png). See the [precision study](REPORT.md#precision-conventions).
* Promotion preserves the rounding of stored coefficients. Run model operations serially in a process. Each adapter temporarily changes the PyTorch default dtype. Loading a NequIP Lightning checkpoint also initializes the upstream global settings if needed.

The built-in trust list covers [MACE-OMAT-0-medium](https://github.com/ACEsuit/mace-foundations/releases/download/mace_omat_0/mace-omat-0-medium.model), the three [NequIP-OAM 0.1 packages](https://doi.org/10.5281/zenodo.18775904), the four files shipped with [sevenn 0.13.0](https://pypi.org/project/sevenn/0.13.0/) and TACE-OAM-L. Other compatible MACE, NequIP and SevenNet weights use the same architecture paths with explicit trust.

## Interpreting phonons

Use one fully periodic frame with a nonsingular cell. Derivatives are at fixed lattice on a smooth, uncapped graph. The adapters reject coincident atoms and neighbors at a cutoff. MACE, NequIP and SevenNet can evaluate sites with zero incoming edges. With directed cutoffs such sites can still affect other atoms. TACE and `LocalModel` require incoming edges at every site. There is no relaxation, acoustic projection or long-range correction. Inspect the force residual before interpreting a soft mode. The validation structures include deliberately distorted, unrelaxed cells.

All 3n branches are returned. Negative signed frequencies denote imaginary modes. The three Γ translations can have tiny signed values from roundoff. A finite mesh alone cannot establish global stability. Point lists use direct Fourier sums and meshes use plane-wise FFTs. The archive stores dense Cartesian matrices per translation, which can be costly for large bases.

```python
from mosaic.phonopy import fold_to_phonopy

ph = fold_to_phonopy(fc, (2, 1, 4))
commensurate = ph.run_qpoints([[0.5, 0, 0.25]])
```

Folding preserves phases at waves where each component of `q * repeats` is integral. Keep the original archive for off-mesh calculations.
