# MOSAIC v0.6.1 compared with v0.6.0

Baseline [bf628a5](https://github.com/brobingo10/MOSAIC/tree/bf628a557c82e8d425d314a937f4a43f1ad8dba4) came from the local v0.6.0 tag. Its source manifest passed before comparison. Both trees used the same Python environments, model files, structures and FP64 conventions. Benchmarks ran before the package version was updated to 0.6.1.

## What changed

- A [single table](../mosaic/_registry.py) defines lazy adapter lookup, option ownership and named defaults. The CLI and Python API use the same options. The NumPy solver and file inspection still work without PyTorch.
- [Checkpoint inspection and authorization](../mosaic/checkpoints.py) precede [weight restoration](../mosaic/_weights.py). Live modules, tensor mappings and file snapshots share provenance handling. Native adapters validate their own architecture and expose energy or receiver functions.
- [Selection](../mosaic/_strategy.py) handles eligibility and batch budgets for planning and building. [Execution](../mosaic/_engines.py) consumes the selected graph or receiver tape. Native and portable MACE share product eligibility and fallback handling. Numerical failures propagate.
- The general engines share [batched derivatives](../mosaic/_derivatives.py) and [IFC assembly](../mosaic/_images.py). The qualified TACE and OMAT kernels retain their specialized paths. See the [extension guide](../FORMAT.md#adding-a-trained-adapter-or-differentiation-strategy).

## Regression checks

All 96 original tests passed across 11 environments. Each environment retained its original skip set. The refactor adds three [policy tests](../tests/test_strategy.py). The combined suite exercised all 99 tests. The runs used `python -m unittest discover -s tests -v` with the matching model opt-ins and checkpoint paths.

| Environment | Passed on release | Passed after |
|---|---:|---:|
| NumPy | 30 | 30 |
| Minimal torch | 66 | 69 |
| Graph | 74 | 77 |
| SchNet | 74 | 77 |
| MACE | 82 | 85 |
| NequIP | 78 | 81 |
| SevenNet | 76 | 79 |
| TACE and TECE | 77 | 80 |
| CHGNet | 77 | 80 |
| MatterSim | 78 | 81 |
| Prophet | 76 | 79 |

An additional local comparison of the old and new general planners matched all 12,744 synthetic combinations tested. It varied support size, degree, depth, parameter count, device policy, affine and field capabilities, engine request and batching. These were planning checks without model evaluation. An AST comparison found unchanged arguments for 49 public functions and methods in the public modules.

The offline checks in the [validation guide](README.md) replayed the existing saved tables against independent native controls. The original 37 sets covered 13,486 ordered blocks with maximum error 4.99e-13 eV/Å². The extension replay including dense Si covered 207,457 blocks in 21 cases with maximum error 4.72e-12 eV/Å². Fresh builds are compared separately below.

## Fresh CPU and GPU builds

An AMD Ryzen Threadripper PRO 9955WX ran CPU builds on one pinned logical CPU. GPU builds used a GeForce RTX 5090 on device 0 with normal host affinity. The processes used one numerical library thread, Python 3.12.16 and PyTorch 2.10.0+cu128. Models were MACE-OMAT-0-medium, its portable TorchScript export, NequIP-OAM-S, SevenNet-0 (11 July 2024), CHGNet-0.3.0 and TACE-OAM-L. The structures were the one-site Cu chain and two-site expanded and dense Si from [check_models.py](check_models.py).

The [driver](benchmark_refactor.py) timed complete `calculate` calls with a loaded model. CUDA was synchronized on both sides. Each case used four separate processes in release, refactor, refactor, release order. Each process warmed up twice and timed five builds. The tables give v0.6.0 → refactor medians over ten measured calls per version. RSS is the maximum Linux process high-water mark across the two runs, including imports, model loading, warm-up and checking. GPU memory is the maximum PyTorch allocation during measured calls including the model, excluding allocator reserves and CUDA context. Both memory columns use MiB.

Median relative runtime change across the ten cases was **+0.1% on CPU** and **+0.1% on CUDA**. Short timings vary with scheduling and clock speed. The [individual measurements](results/refactor.json) include the two process samples per version and numerical maxima, including warm-ups. Initial exploratory timings overlapped test jobs and are excluded. Two initial single-CPU-affinity NequIP CUDA processes aborted at teardown after producing results. The reported CUDA runs used normal affinity.

### CPU

| Model | Structure | Engine | Time (ms) | Change | Peak RSS | Max IFC Δ (eV/Å²) |
|---|---|---|---:|---:|---:|---:|
| CHGNet | Si | fields | 42.03 → 42.04 | +0.0% | 717.7 → 718.0 | 0.00e+00 |
| Portable MACE | Si | product | 37.83 → 38.32 | +1.3% | 826.8 → 821.3 | 9.99e-16 |
| MACE-OMAT | Dense Si | auto → omat | 454.14 → 445.01 | -2.0% | 1163.0 → 1182.5 | 1.78e-15 |
| MACE-OMAT | Si | auto → omat | 36.57 → 36.57 | +0.0% | 939.5 → 939.8 | 5.55e-17 |
| NequIP-S | Cu chain | graph | 12.16 → 12.17 | +0.1% | 787.1 → 787.2 | 0.00e+00 |
| NequIP-S | Cu chain | grouped | 33.73 → 33.94 | +0.6% | 786.0 → 785.8 | 0.00e+00 |
| SevenNet-0 | Cu chain | projected | 516.49 → 515.17 | -0.3% | 745.1 → 745.0 | 0.00e+00 |
| SevenNet-0 | Si | auto → edge | 195.93 → 196.08 | +0.1% | 888.5 → 896.4 | 0.00e+00 |
| SevenNet-0 | Si | edge | 176.34 → 176.44 | +0.1% | 837.7 → 835.4 | 0.00e+00 |
| TACE | Cu chain | auto → tace | 335.98 → 339.85 | +1.2% | 1554.8 → 1555.7 | 0.00e+00 |

### CUDA

| Model | Structure | Engine | Time (ms) | Change | Peak RSS | Peak GPU | Max IFC Δ (eV/Å²) |
|---|---|---|---:|---:|---:|---:|---:|
| CHGNet | Si | fields | 39.49 → 39.53 | +0.1% | 1675.3 → 1675.4 | 30.9 → 30.9 | 1.39e-16 |
| Portable MACE | Si | product | 38.79 → 39.05 | +0.7% | 2008.1 → 1996.1 | 105.4 → 105.4 | 1.89e-15 |
| MACE-OMAT | Dense Si | auto → omat | 54.83 → 54.90 | +0.1% | 2015.2 → 2049.6 | 346.8 → 346.8 | 2.66e-14 |
| MACE-OMAT | Si | auto → omat | 44.53 → 44.58 | +0.1% | 2014.8 → 2015.8 | 108.8 → 108.8 | 8.88e-16 |
| NequIP-S | Cu chain | graph | 11.67 → 11.90 | +1.9% | 1830.2 → 1808.7 | 27.4 → 27.4 | 5.33e-15 |
| NequIP-S | Cu chain | grouped | 68.76 → 67.74 | -1.5% | 1864.7 → 1838.9 | 25.6 → 25.6 | 0.00e+00 |
| SevenNet-0 | Cu chain | projected | 1067.17 → 1054.36 | -1.2% | 1724.4 → 1723.8 | 26.6 → 26.6 | 2.66e-15 |
| SevenNet-0 | Si | auto → edge | 123.38 → 121.00 | -1.9% | 1726.3 → 1725.3 | 135.4 → 135.4 | 1.55e-15 |
| SevenNet-0 | Si | edge | 127.77 → 128.96 | +0.9% | 1725.4 → 1756.6 | 97.9 → 97.9 | 1.11e-15 |
| TACE | Cu chain | auto → tace | 410.39 → 386.67 | -5.8% | 1959.0 → 1959.4 | 716.0 → 716.0 | 4.44e-16 |

### Numerical agreement

Every run used the first saved v0.6.0 table for its own device and case as reference. Both release repeats and refactored builds passed the existing 1e-8 absolute checks. Image translations, nonzero block masks, checkpoint digests, plans and non-energy build metadata matched. Both Fourier gauges were compared at the five [validation wave vectors](../mosaic/_comparison.py). Acoustic and reciprocity values are absolute residuals.

| Maximum absolute value | CPU release repeats | CPU refactor | GPU release repeats | GPU refactor |
|---|---:|---:|---:|---:|
| Energy Δ (eV) | 0 | 0 | 1.78e-15 | 1.78e-15 |
| Force Δ (eV/Å) | 1.3e-15 | 1.3e-15 | 9.91e-15 | 1.11e-14 |
| IFC Δ (eV/Å²) | 1.78e-15 | 1.78e-15 | 2.84e-14 | 2.66e-14 |
| Cell-gauge Hessian Δ (eV/Å²) | 3.55e-15 | 3.55e-15 | 3.55e-14 | 3.2e-14 |
| Position-gauge Hessian Δ (eV/Å²) | 3.55e-15 | 3.55e-15 | 3.55e-14 | 3.2e-14 |
| Signed squared frequency Δ (THz²) | 1.14e-13 | 1.14e-13 | 5.54e-13 | 4.83e-13 |
| Acoustic residual (eV/Å²) | 2.66e-14 | 2.66e-14 | 4.26e-14 | 4.44e-14 |
| Reciprocity residual (eV/Å²) | 1.09e-14 | 1.09e-14 | 1.33e-15 | 1.21e-15 |

### Reproduction

Use the model-specific [environment](../README.md#choose-a-backend-and-environment) and trusted weights. Run the same driver from outside both checkouts, setting `PYTHONPATH` to the tree under test. For example, with absolute paths and new output directories, run

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
driver="$REFACTOR/validation/benchmark_refactor.py"
PYTHONPATH="$RELEASE" python "$driver" "$MACE_CHECKPOINT" baseline --device cpu --case dense
PYTHONPATH="$REFACTOR" python "$driver" "$MACE_CHECKPOINT" candidate --device cpu --case dense --reference baseline
```

Use `--device cuda` with a separate CUDA baseline. For the explicit engine rows pass `--engine` with the indicated name on both sides. The portable comparison used one shared CPU export and its digest via `--sha256`. Each output directory contains the first IFC archive and a JSON report.

## Remaining technical debt

The automatic graph and batch limits are heuristics. They do not bound peak memory on every cell. Some portable programs and affine actions depend on upstream module layouts and PyTorch scripting internals. The pinned TACE path still has a separate planner and precision conventions. Native constructor checks, file fingerprints and dedicated export bridges remain family-specific. The fresh measurements cover representative paths on one host and exclude model loading, full training-checkpoint permutations and the complete archived compatibility matrix.
