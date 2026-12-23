# MOSAIC v0.5.0 compared with v0.4.0

These measurements use the public v0.4.0 tag at `4a3b935f9734d17338f9928169dab5b5a2ce276f`. They cover warm CPU calls on one AMD Ryzen Threadripper PRO 9955WX core. Timings exclude imports, model loading, archive I/O, validation and memory tracing. Each method had a warm-up and five paired trials with alternating order. Times below are medians with observed ranges in parentheses. Ratios divide the earlier median by the new median. MB means 1,000,000 bytes.

[Recorded trials, numerical errors and coverage](validation/release_050.json) · [Benchmark code](validation/benchmark_release.py) · [Memory code](validation/benchmark_memory.py) · [Reproduction](validation/README.md#v050-acceleration-checks)

## Construction

The same La₂IrPt structure, pinned weights, FP64 and tile size 64 were used on each side. v0.4.0 uses one Cartesian row at a time. v0.5.0 uses `row_batch=16`. Results come from `paired.<backend>.records` in the linked data. The block error is the maximum absolute Cartesian entry difference for paired builds in eV/Å², including warm-up. The translation sets and nonzero block masks matched.

| Checkpoint | v0.4.0 ms | v0.5.0 ms | Ratio | Warm build peak RSS, MB | Block error |
| --- | ---: | ---: | ---: | ---: | ---: |
| MACE-OMAT-0-medium | 1660.7 (1641.9–1682.1) | 1046.4 (1043.3–1050.4) | 1.59× | 979.0 → 1040.1 | 1.78e−15 |
| NequIP-OAM-S | 254.7 (253.6–256.1) | 78.8 (78.6–79.4) | 3.23× | 815.6 → 829.8 | 4.86e−15 |
| SevenNet-0, July | 2227.7 (2223.7–2233.4) | 547.9 (540.6–558.7) | 4.07× | 774.3 → 813.9 | 1.78e−15 |

For RSS, use `rss.<backend>-<engine>.records`, trial `warm_build`. Each measurement used a separate process per method, a first build, a reset of that process's Linux RSS high-water mark, then a warm build. RSS includes the model, interpreter and cached pages. This single memory observation per engine differs from RSS in the paired timing process holding two models. Batching increased memory here. Scalar construction remains the default. TACE retains its previous construction path.

## Reusing a saved table

The public [dense Si MACE fixture](validation/results/mace-dense.ifc.npz) has 1,139 translation slabs and six Cartesian coordinates. The same 512 generic wave vectors were used with both versions. These are two independent timings. The frequency call already includes matrix evaluation, mass weighting and the eigensolver.

| Operation | v0.4.0 ms | v0.5.0 ms | Ratio | Peak traced MB | Maximum difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complex cell Hessians | 31.92 (31.55–32.07) | 11.72 (11.56–11.77) | 2.72× | 18.66 → 14.44 | 4.62e−14 eV/Å² |
| All signed frequencies | 31.59 (31.52–31.78) | 12.10 (12.07–12.10) | 2.61× | 2.36 → 2.04 | 6.00e−14 THz |

See `paired.dense.records` for per-call timing, checks and separate `traced` records. Python tracemalloc measures tracked allocations during a separate call, including its output. It excludes preloaded arrays and can miss native workspace. It cannot be compared directly with process RSS. BLAS layout and threading, output size, checkpoint and support can change these results. Mesh FFT and GPU performance are outside this comparison.

## Numerical validation

The [fresh construction checks](validation/fast_check.py) cover chain, La₂IrPt and repeated-image Si on each of four backends. See `fresh.<backend>.records` for the exact model hashes, native controls, sign tests, maximum errors and wrapping checks. No nonzero block set changed relative to stored tables. The largest paired difference from those tables was 9.08e−15 eV/Å². Independent image and complex-wave errors were below 2e−13 eV/Å² on the resolved controls. For TACE Si the release data include an additional local plane check identified by its digest. The public direct supercell alone supplies a folded check for that case. The offline replay count excludes it.

The original 1e−8 absolute component limits remain in force. In `test_coverage`, every test was executed in at least one model environment. Test skips in individual environments reflect optional dependencies and selected model checks. This release measures agreement with the derivative of a chosen energy function. It makes no claim about experimental material accuracy or broad performance across crystal families.
