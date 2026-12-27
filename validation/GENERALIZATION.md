# Acceleration on new checkpoints

MOSAIC chooses an engine from the restored operators, graph, numerical
settings and available resources. A trusted digest authorizes reading a
file. It also identifies archived results and helps protect cached work.
Changing the digest cannot turn an incompatible model into a supported one.

See [engine selection](../ACCELERATION.md#qualified-scope) for the
supported layouts and [loading private fits](../COMPATIBILITY.md) for
constructor, head and type mapping requirements. These checks were run
on the development branch after v0.7.0. The published v0.7.0 measurements
in [the release protocol](RELEASE_070.md) describe the earlier code.

## What was tested

The tests generated **ten fits outside the trust catalog**. Four were
trained from fresh initialization. Six used a gradient update to a fitted
readout. All tests ran in FP64 with the dedicated native environments.
CUDA checks ran on a GeForce RTX 5090, compute capability 12.0, with
PyTorch 2.10.0 and CUDA 12.8. Results below are maximum absolute
differences rounded to three significant figures.

### New architectures and weights

[The test](check_generalization.py) initializes each model with seed
20319 and runs ten Adam steps on [three synthetic SiC cells](fit_custom.py).
The loss fell for every model. On a fourth periodic structure it compares
the optimized engine with projected differentiation. CPU checks exercise
the saved file, a live module and a state dictionary with its template.
On a separate isolated Si–C dimer the reference is the original training
model's full Cartesian Hessian **before serialization**.

| Model | CPU engine | CUDA test | Largest IFC error vs projected (eV/Å²) | Largest IFC error vs native dimer (eV/Å²) |
| --- | --- | --- | ---: | ---: |
| Two-stage density MACE, quadratic | `omat` | `gpu-mace` | 4.11e-15 | 2.22e-15 |
| Two-stage density MACE, cubic | `omat` | `gpu-mace` | 6.74e-15 | 1.89e-15 |
| Three-layer NequIP | `packed` | `gpu-nequip` | 3.11e-15 | 3.77e-15 |
| Two-layer SevenNet with linear biases | `joint` | Rejected as required | 6.66e-16 | 8.67e-17 |

The MACE models use a head named `local-fit`, a 2.65 Å cutoff and
four scalar plus four vector channels. Each first derivative cache stores
16 features and one pair term. The NequIP fit has per-type normalization,
custom type names and different directed Si–C and C–Si cutoffs of 1.96
and 2.45 Å. The biased SevenNet model uses a fully connected readout.
Its bias invalidates the packed and CUDA endpoint shortcuts.

Each CPU run also checks an exact translation cover and a strict IFC
cache on two disconnected dimers. Moving one atom exercises partial
recomputation and reuse of unchanged roots. The same edit is checked after
attaching a saved IFC object. The projected comparisons above include
these cases.

### Fine-tuned readouts

[The fine-tuning test](check_finetuned.py) computes the gradient of a
native Cu₃ energy with respect to a linear readout, takes a normalized
step toward a synthetic target 0.01 eV higher and exports the changed
weights. It verifies the restored tensor exactly and the expected
0.005 eV training-energy change within 1e-9 eV. The held-out triangle has
a different height and no intercell bonds. This makes the full 9 × 9
native Cartesian Hessian an independent reference for every nonzero block.

| Starting model | CPU engines checked | CUDA engine | Largest IFC error vs native CPU (eV/Å²) | Largest IFC error vs native on CUDA build (eV/Å²) |
| --- | --- | --- | ---: | ---: |
| MACE-OMAT-0-medium | `omat` | `gpu-mace` | 1.33e-15 | 7.55e-15 |
| NequIP-OAM-S 0.1 | `packed`, `point` | `gpu-nequip` | 2.44e-14 | 8.44e-15 |
| SevenNet-0 (11Jul2024) | `packed`, `point` | `gpu-sevennet` | 4.88e-15 | 3.55e-15 |
| TACE-OAM-L | `joint`, automatic `point` | `gpu-tace` | 1.11e-15 | 4.88e-15 |
| CHGNet 0.3.0 | `invariant` | No dedicated kernel | 1.54e-13 | — |
| MatterSim v1.0.0 5M | `invariant` | No dedicated kernel | 1.11e-15 | — |

The native columns compare the main CPU engine and the full CUDA build
with native CPU differentiation. Additional point-symmetry checks compare
against the ordinary MOSAIC engine. References use projected rows, the
graph engine for CHGNet and MatterSim, and TACE's native baseline for TACE.

### Accuracy, fallbacks and compatibility

- [The full IFC comparison](compare_release.py) ran 44 times across the
  ten fits. There were **zero missing or extra nonzero blocks**. Maximum
  IFC difference was 1.15e-13 eV/Å² and maximum signed frequency difference
  was 8.08e-8 THz. Each comparison requires errors below 1e-8 for energy,
  forces, IFCs, Fourier transforms in both gauges, dynamical matrices and
  residuals, and a frequency difference below 0.02 THz.
- Unknown files without authorization and incorrect expected digests failed.
  TACE also refused a trust override and used restricted tensor loading.
  Cache attachment refused mismatched provenance. Raw tensor writes that
  bypass PyTorch version counters invalidated active caches.
- [Operator tests](../tests/test_models.py) exercise incompatible MACE
  operators even with a catalog digest, changed angular coefficients, a
  non-default head and cache allocation. [Cache tests](../tests/test_cache_contract.py)
  distinguish route eligibility from the validity of previously stored work.
- Additional controls checked a fixed PBE modality of SevenNet-MF-0 and
  six-layer NequIP-OAM-L, including incremental edits. These are catalog
  models and are excluded from the ten new fits.
- The original public MACE, NequIP, SevenNet and TACE inputs retained
  their automatic CPU engines and agreed with archived force constants
  within 4.89e-14 eV/Å². Shared-host checks are regression controls.
  This work makes no new throughput claim.

## Reproduce the checks

Run from the source root using Python 3.12. Install the corresponding
[backend extra](../INSTALL.md) in a separate environment for each family.
For example, in a fresh MACE environment run

```bash
python -m pip install '.[mace]'
python -m validation.check_generalization mace
python -m validation.check_generalization mace --quadratic
```

In the NequIP and SevenNet environments use the matching command.

```bash
python -m validation.check_generalization nequip
python -m validation.check_generalization sevennet
```

The training scripts create and delete temporary files. They calculate
digests only for their own newly generated files. For externally supplied
models, obtain a digest from a trusted source before loading.

For the readout checks, set the matching environment variable to the
original trusted file in the table above. Run one family per environment.

```bash
MACE_CHECKPOINT=/path/to/mace-omat-0-medium.model python -m validation.check_finetuned mace
NEQUIP_CHECKPOINT=/path/to/NequIP-OAM-S-0.1.nequip.zip python -m validation.check_finetuned nequip
SEVENNET_CHECKPOINT=/path/to/checkpoint_sevennet_0.pth python -m validation.check_finetuned sevennet
TACE_CHECKPOINT=/path/to/TACE-OAM-L.pt python -m validation.check_finetuned tace
CHGNET_CHECKPOINT=/path/to/chgnet_0.3.0_e29f68s314m37.pth.tar python -m validation.check_finetuned chgnet
MATTERSIM_CHECKPOINT=/path/to/mattersim-v1.0.0-5M.pth python -m validation.check_finetuned mattersim
```

On [supported hardware](../ACCELERATION.md#qualified-scope), append
`--cuda` to the MACE, NequIP, SevenNet and TACE commands to run the CUDA
checks. For the independently trained biased SevenNet fixture this checks
that a strict CUDA request fails before differentiation.

## Scope

These synthetic fits test implementation correctness. They do not
establish physical accuracy. The tests cover specific widths, radial
encoders, neighbor rules, coupling tensors and native versions. TACE
requires the reviewed five-layer, 64-channel O(3) program even for its
baseline. MACE's specialized density path requires two stages and one
head. Packed transport needs supported angular paths and unbiased
endpoints. CUDA additionally checks the device, runtime and workspace
bounds. Unsupported programs retain ordinary engines where available.
An unsupported native architecture may fail during loading.
