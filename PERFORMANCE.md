# MOSAIC v0.7.0rc1 compared with v0.6.1

For full builds on these inputs the largest measured gains came from
exact invariant fields on symmetric cells. On distorted Si₈ the fused
CUDA builds used less allocated memory and gave 1.24–2.01× speedups
on the selected inputs. TACE on La₂IrPt traded more memory
for speed. For local edits the anchor setup often determines whether
reuse pays off. Each ratio applies to the stated case.

See the [reproduction procedure](validation/RELEASE_070.md) and
[37 measured rows](validation/release_070.csv) for the fixtures, raw
medians, ranges, reserved and temporary peaks, and numerical checks.
Each pair below lists **v0.6.1 / candidate**. Speedup divides the
first median by the second. Times are wall milliseconds per loaded call.
RSS is process high-water memory in MiB. GPU memory is peak allocated
PyTorch MiB. Max ΔB is the largest absolute Cartesian IFC component
difference in eV/Å² over all signed translations. Same-engine changes
near parity should be treated as overhead or variability.

## CPU builds

| Model | Input | RC route | ms | Speedup | RSS MiB | Max ΔB |
|---|---|---|---:|---:|---:|---:|
| Allegro demo | sic | graph | 8.29 / 8.43 | 0.98× | 766 / 766 | 0 |
| CHGNet | diamond | invariant | 55.18 / 23.45 | 2.35× | 700 / 691 | 1.23e-14 |
| CHGNet | medium | invariant | 1006.40 / 133.06 | 7.56× | 919 / 738 | 2.96e-13 |
| Graph demo | sic | graph | 4.33 / 4.10 | 1.06× | 529 / 529 | 0 |
| NequIP-L | diamond | point | 646.74 / 326.24 | 1.98× | 1051 / 1035 | 1.89e-15 |
| NequIP-M | diamond | point | 134.35 / 74.48 | 1.80× | 842 / 832 | 4e-15 |
| NequIP-M | skew | cover | 195.62 / 80.41 | 2.43× | 874 / 833 | 2.78e-15 |
| NequIP-M | near | point | 202.43 / 117.02 | 1.73× | 874 / 860 | 3.11e-15 |
| OMAT | diamond | omat | 49.79 / 51.37 | 0.97× | 920 / 920 | 0 |
| OMAT | skew | cover | 61.25 / 46.43 | 1.32× | 932 / 922 | 2.66e-15 |
| MatterSim | diamond | invariant | 268.27 / 56.70 | 4.73× | 889 / 882 | 4.84e-14 |
| Prophet-OAME-MBD | chain | grouped | 8553.13 / 8623.69 | 0.99× | 1890 / 1886 | 0 |
| Receiver demo | sic | graph | 4.41 / 4.44 | 0.99× | 563 / 563 | 0 |
| NequIP-S | diamond | joint | 24.13 / 17.35 | 1.39× | 776 / 775 | 3.54e-14 |
| NequIP-S | wire (initial) | graph | 12.70 / 12.90 | 0.98× | 776 / 775 | 0 |
| NequIP-S | si8 | joint | 97.07 / 83.99 | 1.16× | 865 / 863 | 2.75e-14 |
| SchNet demo | diamond | joint | 16.00 / 9.89 | 1.62× | 687 / 688 | 1.11e-16 |
| SchNet demo | skew | cover | 18.62 / 14.41 | 1.29× | 690 / 689 | 3.33e-16 |
| SchNet demo | near | joint | 18.76 / 11.43 | 1.64× | 690 / 690 | 3.33e-16 |
| SevenNet-0 | diamond | point | 215.72 / 78.09 | 2.76× | 845 / 728 | 3.55e-15 |
| SevenNet-0 | si8 | edge | 19610.37 / 19893.65 | 0.99× | 1980 / 1975 | 0 |
| TACE-L | diamond | point | 908.40 / 439.58 | 2.07× | 1743 / 1615 | 3.89e-15 |
| TECE-RRA-1.0 | dimer | grouped | 967.16 / 955.24 | 1.01× | 3583 / 3584 | 0 |
| NequIP-S | wire (final) | graph | 12.14 / 12.42 | 0.98× | 768 / 768 | 0 |

The skew two-copy test preserves per-copy masses and includes a
nontrivial primitive point calculation for NequIP-M. A single
representable position step in the near case removed the period.
NequIP-M still admitted two point operations. The larger SevenNet
case exceeded the lifted-work estimate and retained the original
edge derivative. OMAT retained its polynomial engine on diamond
after checking for an exact period. The 3% slower median there came
with no block change and overlapping timing ranges.

## GPU builds

| Model | Input | RC route | ms | Speedup | RSS MiB | GPU MiB | Max ΔB |
|---|---|---|---:|---:|---:|---:|---:|
| NequIP-M | si8 | fused | 310.26 / 186.33 | 1.67× | 1864 / 1833 | 501.5 / 289.7 | 2.49e-14 |
| OMAT | si8 (one warmup) | fused | 95.32 / 61.80 | 1.54× | 2055 / 1956 | 315.7 / 248.6 | 1.07e-14 |
| OMAT | si8 (three warmups) | fused | 77.12 / 62.01 | 1.24× | 2042 / 1964 | 315.7 / 248.6 | 1.24e-14 |
| NequIP-S | si8 | fused | 33.27 / 16.57 | 2.01× | 1877 / 1809 | 97.9 / 33.8 | 2.66e-14 |
| NequIP-S | wire (initial) | graph | 13.14 / 13.91 | 0.94× | 1877 / 1877 | 27.4 / 27.4 | 0 |
| SevenNet-0 | si8 | fused | 610.06 / 377.62 | 1.62× | 1778 / 1750 | 1198.0 / 416.2 | 2.49e-14 |
| TACE-L | la | fused | 456.82 / 276.86 | 1.65× | 1972 / 2025 | 816.4 / 847.6 | 4.44e-15 |
| NequIP-S | wire (final) | graph | 13.20 / 12.98 | 1.02× | 1845 / 1811 | 27.4 / 27.4 | 0 |

The first two calls in both original OMAT arms were unusually slow.
Moving the measurement window past three warmups reduced the apparent
gain from 1.54× to **1.24×**. Use the latter for steady state.
Single-atom NequIP-S retained the translated graph. Short-circuiting
the repeated model checks recovered the small GPU regression. The CPU
median still differed by 0.28 ms. The TACE allocation increased by
31.2 MiB, and the observed host peak increased by 53 MiB. The CUDA
planner prices the job before allocating its derivative grid.

### Spectrum consumer

On NequIP-S Si₈ at 512 arbitrary q points, the NumPy and automatic
warp paths took **14.69 / 4.60 ms** (3.19×). RSS was 1855 / 1848 MiB
and peak device allocation was 21.0 / 25.6 MiB including a resident
model. The largest squared and signed differences were 3.411e−13
THz² and 1.226e−7 THz. Separate tests exercised cuSOLVER through order
96, negative eigenvalues and small host fallbacks. This timing includes
Fourier formation and transfers. It gives no speed claim for eigenvectors,
a cold compile or a single q point.

## Fixed-anchor edit series

| Device, model | Sites | ms for three full / cached | Attach ms | First / third edit ms | Speedup with setup | RSS MiB | GPU MiB | Max ΔB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cuda:0, OMAT | 36 | 435.6 / 453.7 | 207.2 | 183.2 / 120.9 | 0.66× | 2002 / 2073 | 245.1 / 245.8 | 2e-15 |
| cpu, OMAT | 64 | 2048.3 / 387.0 | 43.8 | 188.4 / 94.7 | 4.75× | 1342 / 1217 | 0.0 / 0.0 | 2.22e-15 |
| cpu, NequIP-S | 36 | 179.5 / 117.0 | 67.0 | 53.7 / 29.1 | 0.97× | 807 / 810 | 0.0 / 0.0 | 4.86e-14 |
| cpu, SevenNet-0 | 36 | 1462.4 / 1109.4 | 464.1 | 550.4 / 278.1 | 0.93× | 905 / 941 | 0.0 / 0.0 | 6.66e-15 |

Each row starts with an available unedited table. The pair of build
times excludes attachment. The speedup column includes it. Only the CPU
OMAT case asserted a trusted, original-engine table. Its retained
numerical payload was about 0.85 MiB. NequIP-S, SevenNet and CUDA
OMAT verified their accelerated anchors with a new original-engine
build. SevenNet and GPU OMAT used aggregate masks. These results do
not isolate architecture effects because chain lengths, attachment
and update strategies vary. In particular, the GPU mask lost even
before verification. Keep reuse opt-in and measure the intended edit
sequence including setup and invalidations.

## Accuracy and limits

Across the 27 isolated four-arm runs there were 328 timed IFC results
and ten timed spectra per version. The maximum raw block discrepancy
was **2.960e−13 eV/Å²**. No nonzero 3 × 3 block was missing or added.
Maximum discrepancies were 2.132e−14 eV in energy and 9.548e−15 eV/Å
in force. Candidate acoustic and reciprocity residuals were at most
8.039e−14 and 1.916e−14 eV/Å². Maximum signed squared and signed
frequency differences were 4.010e−12 THz² and 3.419e−7 THz. A separate
v0.6.1 reader pass reopened 48 files from the first 26 series. The
last series also passed its final-arm readback. Three matched CPU/GPU
controls differed by at most 6.040e−14 eV/Å².

A single host, GPU and set of pinned models cannot establish universal
speedups. Timing jobs used scheduler isolation. Shared correctness,
negative controls and a TECE loader memory refusal are excluded from
medians. The successful TECE row uses the dimer and a larger service
reservation. This study checks implementation agreement. Model
accuracy for a material requires a separate physical assessment.

---

# MOSAIC v0.6.0 compared with v0.5.1

MOSAIC now selects a differentiation engine automatically when a model is identified by content. On the four-atom La₂IrPt cell the generalized MACE product engine took **30–252 ms on one CPU core** for MP-0 small and the two MH checkpoints. That is **12.9–17.8×** faster than the fastest tested v0.5.1 setting for each. The earlier OMAT specialization already performed well. Automatic selection preserved its performance.

[All samples and settings](validation/results/compatibility/benchmarks.json) · [Paired driver](validation/benchmark_compatibility.py) · [Additional measurements](validation/benchmark_extensions.py) · [Reproduction and data](validation/README.md#v060-compatibility-study)

## Complete IFC builds

The table gives warm median milliseconds. The v0.5.1 column takes the fastest **measured** configuration per row and device. The CPU baseline includes scalar and `row_batch=16` where available. The CUDA baseline uses the native default. Both devices also include `--mace-fast` for the pinned OMAT model. A ratio above one favors automatic construction. All MH cases use the `omat_pbe` head.

| La₂IrPt model | CPU v0.5.1 | CPU auto | Ratio | CUDA v0.5.1 | CUDA auto | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| MACE-MP-0 small | 471.64 | 30.23 | 15.60× | 710.86 | 33.89 | 20.97× |
| MACE-MH-0 | 1,050.58 | 59.17 | 17.76× | 1,042.27 | 46.79 | 22.28× |
| MACE-MH-1 | 3,243.76 | 251.75 | 12.89× | 1,461.77 | 72.56 | 20.15× |
| MACE-OMAT-0 medium | 57.45 | 57.25 | 1.00× | 46.90 | 46.34 | 1.01× |
| NequIP-OAM-S | 67.63 | 34.18† | 1.98× | 429.78 | 11.41 | 37.67× |
| NequIP-OAM-M | 440.48 | 219.27† | 2.01× | 2,477.90 | 59.88 | 41.38× |
| NequIP-OAM-L | 1,862.70 | 957.76† | 1.94× | 8,197.13 | 185.46 | 44.20× |
| SevenNet-0 (July 2024) | 544.66 | 259.52† | 2.10× | 3,939.52 | 76.61 | 51.42× |
| TACE-OAM-L | 747.21 | 748.97 | 1.00× | 419.85 | 420.32 | 1.00× |

† CPU edge timings were measured during development, before the final tangent optimization. The raw JSON marks these and the four standalone dense CUDA measurements with `edge_implementation="generic"`. The final implementation reuses sender projections for affine layers. The CUDA La₂IrPt comparisons above used graph or grouped differentiation for NequIP and SevenNet, so they are unaffected. The [research handoff](RESUME.md) separates individual optimization trials from paired timings.

## Other geometries and tradeoffs

- **Dense Si.** For the 3,930 ordered MACE-OMAT blocks, the CPU batch of 16 took 76.53 s. The existing specialized path and automatic selection each took 470.8 ms. The CUDA medians were 51.05 and 51.25 ms, respectively. The slower scalar baseline was omitted. The expanded Si CPU comparisons also omitted the scalar baseline.
- **Portable programs.** The converted MACE-MH-1 model took 253.63 ms on CPU and 66.75 ms on CUDA on La₂IrPt. The Cu chain showed a tradeoff for TACE. Native took 363 ms on CPU versus 1,823 ms for the converted program. CUDA took 381 ms native and 281 ms converted. Keep the dedicated native TACE kernel for CPU throughput when available.
- **Memory.** On La₂IrPt, peak extra CUDA tensor allocation for SevenNet-0 grew from 14.5 to 2,227 MiB using a translated graph. For MACE-MH-1 it fell from 356.5 to 56.6 MiB. These values are increments above the allocations just before each measured build. They exclude cached memory and non-PyTorch allocations. Consider an explicit receiver engine on a memory-constrained device.
- **Startup.** The first automatic La₂IrPt MACE-MH-1 build in the paired process took 319 ms on CPU and 1,339 ms on CUDA. The warm interquartile ranges were 251.4–252.4 and 72.4–72.6 ms. Loading, JIT initialization and shared imports make the first call and repeated use different workloads.
- **Additional models.** The four archived standalone CUDA timings for dense Si used the earlier edge implementation. Median times were 31.65, 456.55 and 3,605.87 ms for NequIP S, M and L, and 314.02 ms for SevenNet-0. These five-round measurements have two warm-ups and no baseline ratio. The release contains numerical controls for the newly supported architectures. It makes no speed claim for them relative to a missing v0.5.1 adapter.

## Method and limits

Measurements used an AMD Ryzen Threadripper PRO 9955WX, one pinned CPU core and one PyTorch thread, an NVIDIA RTX 5090, Python 3.12.16 and PyTorch 2.10.0. The driver checks the pristine v0.5.1 source manifest, loads both packages in one process and builds complete FP64 tables from identical inputs. The timing includes construction and return of the table to the host. Loading, conversion, disk I/O, verification and subsequent phonon queries are excluded. CUDA is synchronized before and after each build.

The 30 paired records comprise 16 CPU and 14 CUDA comparisons. Each method has a separate first call, then three warm-ups and seven measured rounds with rotating and reversed order. The TACE chain uses one warm-up and three rounds. Each result was checked against the same reference for ordered blocks, energies, forces, translational residuals, reciprocity, complex Hessians in both gauges and signed squared frequencies. The [offline audit](validation/summarize_compatibility.py) checks recorded error bounds and recomputes quartiles, medians and ratios. Geometry, model, hardware, memory and batching all affect the choice of engine. Small differences near parity are within ordinary run-to-run variation.

---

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
