# Reproducing the v0.7.0 candidate comparisons

The archived results and the procedure below refer to **0.7.0rc1**.
To compare **0.7.0** against v0.6.1, point `rc` in the example below
to the v0.7.0 checkout and add `--candidate-version 0.7.0` to the summary
command. For rc2 use `--candidate-version 0.7.0rc2`. Both candidate arms
must have the same version. Keep new runs separate from the archived
measurements.

The [measurements](release_070.csv) summarize loaded-model runs on the
same hardware with fresh interpreters. The baseline is the untouched
v0.6.1 tree at `fda4c669404f91fc1c674288085de6535ba7f82f`. The SHA-256
of its SHA256SUMS is
`0718c80bafe63a3055af8f1576944a9de3eab69ad5b4c0ea4e7474be1f154f19`.
Use those sources and this candidate side by side. Keep the two imports
separate. Each model needs its [own environment](../COMPATIBILITY.md)
and the corresponding pinned local weight file. No additional download
or trust override is part of the test.

## Portable procedure

Run this Bash example on a dedicated host with one physical CPU thread
and, for CUDA, an idle explicitly selected GPU. On a managed host use
its scheduler for all computation. The example assumes absolute paths
and a shared Python executable for the two versions within a model.
Set `NEQUIP_CHECKPOINT` to the appropriate S, M or L file.
Use a fresh result directory for each comparison.

```bash
set -euo pipefail
old=/absolute/path/to/v0.6.1
rc=/absolute/path/to/v0.7.0rc1
out="$PWD/cpu-m"
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONHASHSEED=0 NVIDIA_TF32_OVERRIDE=0 CUDA_VISIBLE_DEVICES=""
tree=("$old" "$rc" "$rc" "$old")
args=(compare diamond skew near --model nequip --device cpu)
for arm in 0 1 2 3
do
    extra=()
    if (( arm )); then extra+=(--reference "$out/0"); fi
    if (( arm == 3 )); then extra+=(--candidate "$out/1"); fi
    PYTHONPATH="${tree[$arm]}" python -B -P "$rc/validation/release_bench.py" \
        "${args[@]}" --output "$out/$arm" "${extra[@]}"
done
python -B "$rc/validation/summarize_release.py" "$out" > "$out/summary.csv"
```

For GPU use one GPU UUID in `CUDA_VISIBLE_DEVICES` and `--device cuda:0`.
The logical device in the CSV is relative to that mask. In each
environment verify the installed packages against the selected extra.
Repeat the same four arms for each row group. Inputs within a group
share one model in the indicated order. W and R are warmups and timed
trials **per arm**. The three NequIP sizes all use `--model nequip`.

| Run | Model | Task and fixtures | W / R |
| --- | --- | --- | --- |
| cpu-s | S | compare diamond wire si8 | 1 / 3 |
| cpu-m | M | compare diamond skew near | 2 / 5 |
| cpu-l | L | compare diamond | 1 / 3 |
| cpu-seven | sevennet | compare diamond si8 | 1 / 3 |
| cpu-mace | mace | compare diamond skew | 1 / 3 |
| cpu-tace | tace | compare diamond | 1 / 3 |
| cpu-ms | mattersim | compare diamond | 1 / 3 |
| cpu-chg | chgnet | compare diamond medium | 1 / 3 |
| cpu-schnet | schnet | compare diamond skew near | 2 / 5 |
| cpu-prophet | prophet | compare chain | 1 / 3 |
| cpu-tece-dimer | tece | compare dimer | 1 / 3 |
| cpu-graph, cpu-receiver, cpu-allegro | graph, receiver, allegro | compare sic | 2 / 5 |
| gpu-m, gpu-seven, gpu-mace | M, sevennet, mace | compare si8 | 1 / 3 |
| gpu-mace-warm | mace | compare si8 | 3 / 5 |
| gpu-s | S | compare si8 wire | 2 / 5 |
| cpu-wire, gpu-wire | S | compare wire | 2 / 7 |
| gpu-tace | tace | compare la | 1 / 3 |
| gpu-spectra | S | spectra si8 | 2 / 5 |
| cache-mace | mace | cache edit64 --trusted | 1 / 3 |
| cache-nqs | S | cache edit36 | 1 / 3 |
| cache-seven | sevennet | cache edit36 --aggregate | 1 / 3 |
| cache-cuda | mace on CUDA | cache edit36 --aggregate | 1 / 3 |

Override `--warmups` and `--repeats` where indicated. The initial wire
measurements preceded a short-circuit for single-site NequIP-S planning.
Use cpu-wire and gpu-wire for the final policy. The initial builds and the first few
CPU rows predate the optional final-arm old-reader check. The separate
readback job uses the same frozen old reader. No benchmark uses
`acceleration="off"` as a stand-in for the old source.

## Reading the measurements

The host was an AMD Ryzen Threadripper PRO 9955WX with a GeForce RTX
5090 on physical board 1, driver 595.112.07, PyTorch 2.10.0+cu128 and
one pinned thread. GPU 0 was occupied by unrelated work. The scheduler
reserved the whole MOSAIC measurement lane for timed jobs. GPU clocks
and unrelated system work were uncontrolled. Shared correctness runs
do not contribute timings. Times are medians of the individual timed
calls pooled over two fresh arms per version. The CSV includes min and
max. These small samples show engineering tradeoffs on this host.
There is no population confidence interval.

Each loaded build includes support construction, policy, differentiation,
scatter, table checks and device synchronization. Separate plans,
checkpoint loading, garbage collection, saving and accuracy checks are
outside the clock. A cache sample sums the three edits in order. It
starts with an existing anchor on each side. The candidate attaches
anew per trial. `rc_total_ms` includes attachment and
`including_setup` divides old full time by this median. The initial
creation of the existing table is excluded. Spectrum calls include
host Fourier work and transfer, with a reusable context. Each version
uses its own checked table from the same input.

RSS is the per-process high-water mark sampled after each timed call,
maximized over measured trials, including models, earlier cases, warmups
and previous checks. Linux reports KiB, converted here to MiB. GPU
fields are PyTorch's peak allocated, peak reserved and peak allocated
minus live bytes at entry, maximized over timed steps. A CUDA context,
external library workspaces and other processes are outside allocator
counts. For CPU rows GPU fields are zero. The private run receipts also
record the scheduler, watchdog maxima and sampled board usage.

`diamond` and `medium` are two-site Si cells with off-diagonal cell
entries 4.375 and 3.5 Å. `skew` doubles the expanded cell with shear,
wraps, permutation and an isotope. `near` changes one coordinate by one
representable step. `si8` is distorted cubic silicon, `wire` and
`chain` are different periodic copper controls, `dimer` is Si–Cu,
`la` is La₂IrPt and `sic` is a Si/C demonstration. The edit fixtures
are disordered Cu/Ni chains with a fixed random seed. SchNet, receiver,
graph and Allegro are deterministic interface demonstrations.

Each saved/reloaded IFC is compared with the first frozen arm. Require
identical structures, ordered translations and every signed nonzero
3 × 3 mask. Check absolute energy, force, raw IFC, acoustic and
reciprocity residuals, complex gauges, dynamical matrices, periodicity,
time reversal, eigen-equation residuals and signed squared frequencies
below 1e−8 in their respective units. The full-build signed THz safety
gate is 0.02 near zero. Cache and solver runs impose 2e−6. The spectral
control checks signs away from squared magnitudes below 1e−8 THz².
The separate CUDA suite includes negative and nearly zero modes.
The comparison driver saves all trials including warmups. Its release
summary checks archive digests and rejects incomplete arms.

## Targeted checks

```bash
python -m unittest discover -s tests -v
MODEL_MODE=mace python -m unittest discover -s tests -p 'test_cache*.py'
MODEL_MODE=nequip NEQUIP_SIZE=S python -m unittest discover -s tests -p test_cache_contract.py
MODEL_MODE=sevennet python -m unittest discover -s tests -p test_cache_contract.py
MODEL_MODE=nequip NEQUIP_SIZE=M python -m unittest discover -s tests -p test_cuda_policy.py
python -m validation.check_cuda_images
python -m validation.check_cuda_spectrum
```

Select the appropriate model file and environment before each command.
The CUDA tests need a visible current device. The image suite needs
e3nn 0.6.0. No benchmark script schedules hardware or configures shared
leases on behalf of the caller.
