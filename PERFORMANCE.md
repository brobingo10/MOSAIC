# MACE-OMAT construction in v0.5.1

The opt-in bond response built all 68 ordered La₂IrPt blocks on one CPU core in **58.98 ms**. This was **26.86×** faster than the v0.5.0 scalar default and **17.20×** faster than its CPU `row_batch=16` option. Invoking v0.5.1 without the switch retains the ordinary builder.

[Recorded trials](validation/release_051.json) · [Timing and memory code](validation/benchmark_mace.py) · [Native checks](validation/check_mace.py) · [Reproduction](validation/README.md#v051-mace-qualification)

## Paired construction measurements

| Workload and engine | Median ms (range) | vs. scalar | Host RSS MB | GPU allocated MB |
| --- | ---: | ---: | ---: | ---: |
| La₂IrPt CPU · v0.5.0 scalar | 1,584.18 (1,568.07–1,622.55) | 1.00× | 982.2 | — |
| La₂IrPt CPU · v0.5.0 batched | 1,014.46 (1,011.44–1,019.57) | 1.56× | 1,045.1 | — |
| La₂IrPt CPU · v0.5.1 fast | 58.98 (58.64–59.80) | 26.86× | 978.4 | — |
| La₂IrPt CUDA · v0.5.0 scalar | 1,062.40 (1,061.53–1,063.11) | 1.00× | 2,078.7 | 123.0 |
| La₂IrPt CUDA · v0.5.1 fast | 49.83 (49.76–49.95) | 21.32× | 2,131.1 | 117.9 |
| Dense Si CUDA · v0.5.0 scalar | 17,077.91 (17,066.31–17,097.95) | 1.00× | 2,094.9 | 156.2 |
| Dense Si CUDA · v0.5.1 fast | 54.85 (54.39–55.00) | 311.36× | 2,114.9 | 363.6 |

Ratios divide the earlier scalar median by the method median on the same device and geometry. The two-site dense Si fixture has 46 neighbors per site and 3,930 ordered blocks. Its large GPU speedup comes with increased live tensor memory. The v0.5.0 CPU row batch has no CUDA counterpart.

**Protocol.** The reference is the published v0.5.0 source at `4020726d85608ce9f046e48e4bb7565117e27d90`. Both packages loaded their own copy of MACE-OMAT-0-medium, default head, FP64 and tile 64. Linux used one AMD Ryzen Threadripper PRO 9955WX logical CPU, one thread and an NVIDIA GeForce RTX 5090 for CUDA. Each synchronized wall time includes support planning, derivatives, assembly and returning host arrays. Model loading, serialization, correctness checks and wave queries are excluded. The table uses `steady`, five alternating paired trials after three warm-ups for each method. Each memory figure uses one subsequent build after three warm-ups in an isolated process for that method. Linux RSS includes the interpreter, libraries, model and cache. GPU allocation measures peak live PyTorch tensors, including model weights. Allocator reservations are recorded separately. MB denotes 1,000,000 bytes.

**Startup matters.** The first fast builds after loading in the paired La₂IrPt runs took 295.6 ms on CPU and 854.7 ms on CUDA. The earlier `initial` series used one warm-up and still showed substantial TorchScript startup in the first timed CUDA call. We therefore repeated every comparison with three warm-ups. The initial five-trial fast medians were 59.59 ms on La₂IrPt CPU, 49.51 ms on La₂IrPt CUDA and 54.49 ms on dense Si CUDA. All trials are retained. Timing distributions depend on hardware and executor state.

## Independent numerical checks

The CPU and CUDA paths each passed the Cu chain, La₂IrPt, unequal-degree CuSiAl, expanded Si and dense Si controls. The first three used fresh derivatives of an independently loaded native energy on CPU. The Si cases used resolving archived rows and skew planes, respectively. The following maxima are over five structures per device, in eV/Å².

| Device | Ordered block error | Generic complex matrix error | Missing or extra blocks |
| --- | ---: | ---: | ---: |
| CPU | 2.149e-13 | 8.669e-13 | 0 |
| CUDA | 2.132e-13 | 8.935e-13 | 0 |

The absolute component gate remains strictly below 1e−8. The native La₂IrPt image error was 1.803e-13 eV/Å² on CPU. Every timed comparison checked the translation list, block mask, energy, forces, raw blocks, complex waves, signed frequencies and sum-rule residuals against the tag. MACE-MP-0-small and three MACE-MH head selections used the generic fallback and matched the tag exactly on the tested CPU blocks. These are checks of derivatives of the specified energy models. The speed ratios have no implication for predictive accuracy on materials.

---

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
