# Reproducing the energy derivative tests

For tests on independently trained models and fine-tuned weights, see [architecture-based dispatch](GENERALIZATION.md).

For the v0.7.0rc1 measurements use the [paired release protocol](RELEASE_070.md), [measurements](release_070.csv) and [execution guide](../ACCELERATION.md). The earlier native controls remain available below.

The [report](../REPORT.md) explains the image chain rule and the numerical controls. All commands here run from the calculator root. The v0.4.0 experiments promote the angular constants stored with each model. [Historical 0.1 results](legacy.md) use the legacy TACE convention.

See the [v0.6.1 refactor comparison](REFACTOR.md) for the paired CPU and CUDA build checks, memory measurements and test coverage.

## Offline checks

Install the base package from the [quick start](../README.md#five-minute-quickstart). Run these commands in the checkout or extracted source distribution. No checkpoint, PyTorch, network connection or additional data directory is needed.

```bash
python -m validation.verify_release
python -m validation.replay_models --summary
python -m validation.replay_models
python -m unittest discover -s tests -v
```

The expected summary is **37 reference sets, 31 resolved cases and 13,486 ordered blocks**. The largest measured absolute block component error was 4.99 × 10⁻¹³ eV/Å². The replay reads saved **native total-energy derivatives** and the corresponding MOSAIC IFCs. It checks forces, energy, all Cartesian rows after folding, individual image blocks where uniquely resolvable, complex Fourier matrices and mass-weighted eigenpairs. The repeated-basis calculation is part of the live study. Unit tests requiring unavailable extras or explicit checkpoint opt-in are skipped. The saved arrays are pickle-free.

Each structure in [results](results/) has a JSON summary and a `.native.npz` file. The latter contains `rows[i, α, t, j, β]` for atom i in the origin cell and j in cell t of the repeat. Cell enumeration uses C order with z fastest. Each row of `labels` gives `i, j, t, Rx, Ry, Rz`. An empty map identifies a folded-only check. The archive also contains the primitive energy, central forces, repeat counts, unwrapped structure and model digest. The corresponding `.ifc.npz` is in the same directory, except for [La₂IrPt with MACE](../examples/la.mace.ifc.npz), [TACE](../examples/la.tace.ifc.npz), [NequIP-OAM-L](../examples/la.nequip.ifc.npz) or [SevenNet-0](../examples/la.sevennet.ifc.npz). The prefix `nequip-` alone denotes OAM-L. The smaller models use `nequip-s-` and `nequip-m-`.

The five additional `.projections.npz` files hold independent skew-cell derivatives for dense Si with MACE and expanded Si with NequIP or SevenNet. They store normalized directions and a leading direction axis on the native energy, forces and rows. The residue index t is the dot product of the direction and R modulo the prime period. The labels refer to the reconstructed cubic repeat. The replay compares **each raw skew-cell sum** and the individual reconstructed blocks. It also compares the full OAM-S reconstruction to a separate direct 250-atom calculation.

## v0.6.0 compatibility study

The baseline is [v0.5.1](https://github.com/brobingo10/MOSAIC/tree/v0.5.1) at `24d3ba7971293f9e1da7fccd83572f27889ea197`. Its numerical fixtures are unchanged. The [additional arrays and reports](results/compatibility/) ship in the source distribution. In the base NumPy environment run

```bash
python -m validation.extended_models replay --summary
python -m validation.extended_models replay --summary --include-dense
python -m validation.summarize_compatibility --table
```

The first command covers 17 additional cases and 56,169 ordered image blocks. The second includes these plus four high-coordination Si cases with 151,288 more blocks. The larger replay uses all 21 IFC archives and independent energy derivatives, including the raw skew-cell projections. Run either replay to suit the available time. Together with the original 31 resolved cases the total is **52 cases and 220,943 ordered blocks**. Five alternative reconstructions of the same structures count once. The folded TACE Si control remains separate.

The third command audits the recorded measurements, identities, case coverage, error bounds, timing samples, quartiles and speed ratios. It needs no GPU. The [checks](results/compatibility/checks.json) cover automatic builds on CPU and CUDA, the independent references and 32 deterministic MACE architectures per device. The final affine transport was compared separately to the same stored tables for all 38 CPU and 12 CUDA cases that used `edge`, including portable reloads. Each comparison recorded at least one active tangent layer. The maximum absolute change was 1.80 × 10⁻¹³ eV/Å². These checks are listed in `edge_regression` and counted separately from the independent reference totals.

The [conversion report](results/compatibility/conversions.json) covers 27 exports with native comparisons and 47 reload cases per device. Each CPU reload used only the graph dependencies. CUDA reloads ran three times apiece in an environment with PyG and e3nn installed. The [timing data](results/compatibility/benchmarks.json) include the per-trial samples, versions and method settings. See [measurement scope](../PERFORMANCE.md) for which studies preceded the final affine transport optimization.

### Sources and environment

Use the [dependency groups](../pyproject.toml) in separate environments with Python 3.12.16 and PyTorch 2.10.0. The CPU-only graph environment omits native MLIP packages, PyG and e3nn. CUDA checks used the cu128 build. MatterSim used ASE 3.26.0 and setuptools 80.9.0. The optional `weights` checks used safetensors 0.8.0. The [checkpoint catalog](../mosaic/checkpoints.py) contains exact file digests.

- CHGNet 0.4.2 includes the 0.2.0, 0.3.0 and r2scan training files under `chgnet/pretrained`.
- [MatterSim v1.0.0 5M](https://raw.githubusercontent.com/microsoft/mattersim/651a141af7a01f375d5253a8f7f22c94d153add7/pretrained_models/mattersim-v1.0.0-5M.pth) uses the M3Gnet architecture.
- [TECE-OAM-RRA-1.0](https://huggingface.co/xvzemin/tace-foundations/resolve/aa4a36a9f6a4d68d3090c0b568a7d42b8b4ef7d9/TECE-OAM-RRA-1.0.pt) uses the `tace` extra.
- [Prophet-OAME-MBD](https://huggingface.co/kairosmaterial/prophet/resolve/f9a54df874ba52b8b35e7d3f7f348b46e0135563/prophet-oame-mbd.pt) weights © 2026 Kairos Materials, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode). The study promoted the local energy model to FP64 for differentiation. No model weights are included.
- The [generated models](extended_models.py) test local Allegro, PyG SchNet and two custom PyTorch examples. The [MACE product controls](check_polynomial.py) vary correlation, depth, head, readout, interaction and product layouts. Eight cases exercise nonlinear gated residuals. Generated parameters are numerical controls with no fit quality claim.

### Reproduce checks with models

Use a trusted file matching one of the archived digests. For the original models the checker looks up the correct branch selections and geometries. Examples below use separate native environments as needed. Add `--device cuda` to the native checks for GPU execution.

```bash
python -m validation.check_compatibility "$MODEL_FILE"
python -m validation.check_polynomial
python -m validation.extended_models check chgnet --checkpoint "$CHGNET_CHECKPOINT"
python -m validation.extended_models check nequip-l --checkpoint "$NEQUIP_L_CHECKPOINT"
python -m validation.extended_models check schnet
```

To regenerate a reference use `record` with a new `--directory`. Use the same directory for replay. The reference routine differentiates complete periodic energies independently of the IFC builder. It chooses the supercells from the declared graph reach. The custom models use their declared energy forward as the reference. The rigidly translated, repeated or folded geometry is part of the validation contract.

To check a portable program, first export on CPU in the native environment. Use the returned digest for the second command in a clean graph environment.

```bash
python -m validation.portable export mace-la converted.pt --checkpoint "$MACE_CHECKPOINT"
python -m validation.portable check mace-la converted.pt --minimal --sha256 "$PORTABLE_SHA" --also mace-chain mace-si mace-dense
```

To reproduce paired builds, extract the unmodified baseline separately. The benchmark verifies its source manifest before importing it. Set one CPU thread and pin the process as appropriate for your machine.

```bash
mkdir baseline-051
git archive v0.5.1 | tar -x -C baseline-051
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m validation.benchmark_compatibility baseline-051 "$MACE_CHECKPOINT" --cases la
python -m validation.benchmark_compatibility baseline-051 "$MACE_CHECKPOINT" --cases dense --skip-default --device cuda
python -m validation.benchmark_extensions nequip-l --checkpoint "$NEQUIP_L_CHECKPOINT" --device cuda --warmup 2 --rounds 5
```

The paired driver accepts `--portable`, `--portable-sha256`, model selections and a separate `--sha256` for trusted weights outside the baseline catalog. Prefer the paired measurements when comparing with v0.5.1. Standalone extension measurements have no v0.5.1 reference time.

## Verify a source release

`validation.verify_release` compares every file listed in `SHA256SUMS` with its recorded digest and checks the library version against `pyproject.toml`. The [release notes](../CHANGELOG.md) identify the separate pre-release research snapshot. In a Git checkout, add `--tracked` to require exact coverage of the Git index. The `--dist` option checks the wheel and source distribution. To build both from a checkout, use

```bash
python -m pip install build
python -m build
python -m validation.verify_release --tracked --dist dist
```

The wheel installs `mosaic` and its console entry point. The additional validation modules, tests, example data and report are in the source distribution. The model weights are distributed by their authors.

## Fresh calculations

Use separate Python environments and the backend extras from the [installation guide](../INSTALL.md#choose-a-backend). We used Python 3.12.16, PyTorch 2.10.0 and ASE 3.29.0. MACE, SevenNet and TACE used NumPy 1.26.4 and matscipy 1.1.1. NequIP used NumPy 2.2.6 and matscipy 1.3.0. The per-case summaries list backend versions. The following commands use one CPU thread and a fresh process per case.

For each backend, start a new shell and use a different environment directory. For example, the following sets up MACE on Linux x86-64 with CPU PyTorch before installing the backend. Substitute `nequip`, `sevennet` or `tace` in both the environment name and the extra to change backends. The package requirements are recorded in [pyproject.toml](../pyproject.toml).

```bash
python -m venv .venv-mace
. .venv-mace/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install '.[mace]'
python -m pip check
```

The following examples write to new paths. Use a fresh copy of the source tree for reruns, or select distinct output names. Generating all the native rows can be expensive. Use the offline checks for a quick numerical regression. The published study loads only the specific [checksummed files](../REPORT.md#5-reproducibility-and-limits). Use the `mosaic validate` interface for other compatible files.

### Fits made from scratch

In each of the three corresponding environments, run the matching line below from the source tree. Each destination must be new. Skip a command if you already made that fit in the [main guide](../README.md).

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m validation.fit_custom mace trial-mace
python -m validation.fit_custom nequip trial-nequip
python -m validation.fit_custom sevennet trial-sevennet
```

[fit_custom.py](fit_custom.py) initializes a small energy model, runs ten full-batch Adam steps and requires a decrease in mean squared error. The three synthetic energy targets are given in eV. The fourth geometry is held out. The program differentiates the complete in-memory upstream model **before** any export. It then reloads the new checkpoint through MOSAIC and compares every ordered image against those original derivatives. The NequIP test also runs the upstream package builder and checks the resulting `.nequip.zip` against the same pre-export reference. The network is illustrative and has no materials-science calibration.

Each directory contains the fitted file, `training.extxyz`, `heldout.extxyz`, a JSON summary, raw native rows and a solver archive. Checkpoints are executable and stay local to the run. Binary checkpoint hashes can differ between runs, for example because Lightning embeds data paths. Compare predictions and derivatives. The supplied `custom-*` records replay without a model or training environment. A fresh `python -m unittest discover -s tests -p test_custom.py -v` runs the available fits, compares direct and skew references, checks sites with no incoming edges, tests digest and model selection errors and reverses all translations as a negative control.

### A personal checkpoint

Use `mosaic describe` to identify the parsed architecture. Start with `mosaic validate --plan-only` for a small cell. With `--method auto`, the validator tries a direct repeat using the coordinate ranges of each ordered pair. It tests which axes can be omitted without collisions. If that repeat exceeds 256 atoms and a shorter prime-period skew repeat exists, it chooses skew cells. The plan reports how many native calls will be made and how many atoms there are per call. This is a size estimate. The derivative memory also depends on layer widths and edge counts.

```bash
export SEVENNET_CHECKPOINT=trial-sevennet/fit.pth
mosaic describe --backend sevennet --trust-checkpoint
mosaic validate trial-sevennet/heldout.extxyz --backend sevennet --trust-checkpoint --plan-only
mosaic validate trial-sevennet/heldout.extxyz --backend sevennet --trust-checkpoint \
  --repeats 5 5 5 --save checked.npz
mosaic validate checked.npz --backend sevennet --trust-checkpoint --method skew
```

The public `validate` path uses the selected loaded model and the complete upstream energy forward. It accepts structures or IFCs that include the model identity, energy and forces. It rejects collisions, mismatched provenance, nonfinite errors and threshold violations, and never writes an unsuccessful result. Phase reversal and Γ-only differences are reported for personal fits. Some valid systems have an even or identically zero response, so the negative controls are enforced only for the recorded benchmark cases known to be sensitive.

### SevenNet

The July and May SevenNet-0 files, SevenNet-MF-0 and SevenNet-l3i5 come with [sevenn 0.13.0](https://pypi.org/project/sevenn/0.13.0/). The following commands use their local paths from the installed SevenNet package.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seven_path() {
  python -c 'from sevenn.util import pretrained_name_to_path; import sys; print(pretrained_name_to_path(sys.argv[1]))' "$1"
}
export SEVENNET_CHECKPOINT="$(seven_path 7net-0)"
MOSAIC_TEST_SEVENNET=1 python -m unittest discover -s tests -v
for case in la chain si; do
  python -m validation.check_models sevennet "$case" \
    --save "sevennet-$case.ifc.npz" --save-reference "sevennet-$case.native.npz" > "sevennet-$case.json"
done
python -m validation.check_projections sevennet-si.ifc.npz sevennet-si.projections.npz \
  --backend sevennet > sevennet-si.projections.json
for model in 7net-0_22may2024 7net-l3i5; do
  python -m validation.check_models sevennet la --checkpoint "$(seven_path "$model")" \
    --save "$model-la.ifc.npz" --save-reference "$model-la.native.npz" > "$model-la.json"
done
for modal in PBE R2SCAN; do
  python -m validation.check_models sevennet la --checkpoint "$(seven_path 7net-mf-0)" --modal "$modal" \
    --save "mf-$modal.ifc.npz" --save-reference "mf-$modal.native.npz" > "mf-$modal.json"
done
```

For the longer models, download [SevenNet-Omni](https://github.com/MDIL-SNU/SevenNet/releases/download/v0.12.0.cp/checkpoint_sevennet_omni.pth) and [SevenNet-Omni-i12](https://github.com/MDIL-SNU/SevenNet/releases/download/v0.12.1.cp/checkpoint_sevennet_omni_i12.pth) into the working directory. The independent study checks their release digests explicitly. MOSAIC uses the same custom-checkpoint loader for these files.

```bash
python -m validation.check_models sevennet la --checkpoint checkpoint_sevennet_omni.pth \
  --modal omat24 --save omni.ifc.npz --save-reference omni.native.npz > omni.json
python -m validation.check_models sevennet la --checkpoint checkpoint_sevennet_omni_i12.pth \
  --modal mpa --save i12.ifc.npz --save-reference i12.native.npz > i12.json
```

### NequIP

Download the original [NequIP-OAM S, M and L eager packages](https://doi.org/10.5281/zenodo.18775904) to a `weights` directory under the checkout. Keep their original filenames. To test one model, select just its size in the loop. The opt-in tests verify CLI builds and independently differentiate the Cu chain. The final command for each size obtains the 3D reference from repeated native energy evaluations.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
packages=weights
for size in S M L; do
  export NEQUIP_CHECKPOINT="$packages/NequIP-OAM-$size-0.1.nequip.zip"
  MOSAIC_TEST_NEQUIP=1 python -m unittest discover -s tests -v
  case "$size" in
    S) key=nequip-s ;;
    M) key=nequip-m ;;
    L) key=nequip ;;
  esac
  for case in la si chain; do
    python -m validation.check_models nequip "$case" \
      --save "$key-$case.ifc.npz" --save-reference "$key-$case.native.npz" > "$key-$case.json"
  done
  set --
  if [ "$size" = S ]; then set -- --direct "$key-si.native.npz"; fi
  python -m validation.check_projections "$key-si.ifc.npz" "$key-si.projections.npz" "$@" \
    > "$key-si.projections.json"
done
```

### MACE and TACE

Download [MACE-OMAT-0-medium](https://github.com/ACEsuit/mace-foundations/releases/download/mace_omat_0/mace-omat-0-medium.model) to `weights/mace-omat-0-medium.model`. In the MACE environment run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MACE_CHECKPOINT=weights/mace-omat-0-medium.model
MOSAIC_TEST_MACE=1 python -m unittest discover -s tests -v
for case in la si chain dense; do
  python -m validation.check_models mace "$case" \
    --save "mace-$case.ifc.npz" --save-reference "mace-$case.native.npz" > "mace-$case.json"
done
python -m validation.check_projections mace-dense.ifc.npz mace-dense.projections.npz \
  --backend mace > mace-dense.projections.json
```

The additional MACE benchmarks use [MACE-MP-0 small](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model) and the [MACE-MH releases](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mh_1). With the downloaded files in the current directory run

```bash
python -m validation.check_models mace la --checkpoint 2023-12-10-mace-128-L0_energy_epoch-249.model \
  --save mp0.ifc.npz --save-reference mp0.native.npz > mp0.json
for selection in "0 omat_pbe" "1 omat_pbe" "1 matpes_r2scan"; do
  set -- $selection
  python -m validation.check_models mace la --checkpoint "mace-mh-$1.model" --head "$2" \
    --save "mh-$1-$2.ifc.npz" --save-reference "mh-$1-$2.native.npz" > "mh-$1-$2.json"
done
```

Download [TACE-OAM-L](https://huggingface.co/xvzemin/tace-foundations/resolve/main/TACE-OAM-L.pt) to `weights/TACE-OAM-L.pt`. In the TACE environment run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TACE_CHECKPOINT=weights/TACE-OAM-L.pt
MOSAIC_TEST_TACE=1 python -m unittest discover -s tests -v
for case in la si chain; do
  python -m validation.check_models tace "$case" \
    --save "tace-$case.ifc.npz" --save-reference "tace-$case.native.npz" > "tace-$case.json"
done
```

The [legacy checks](legacy.md) include the optional Phonopy bridge, the mesh and the earlier TACE convention. With the `plots` extra, `python -m validation.plot_response` regenerates the chain figure from the saved arrays.

## Independence and acceptance

For published models [reference.py](reference.py) reads the checkpoint a second time with a separate loader. The [native controls](../mosaic/_native.py) construct the upstream graph, evaluate the complete scalar energy and use PyTorch twice to obtain central Hessian rows. They have no imports from the graph planner, image derivative code, accumulator or phonon solver. ASE edge tuples supply independent labels. For directed cutoffs the first walk finds every possible energy center in reverse and the second follows its incoming neighbors. A mapping collision raises an exception before any claim of image resolution. The dimensions, repeats, basis shifts and negative controls are specified in [check_models.py](check_models.py).

The target for maximum absolute Cartesian block and complex-matrix errors is strictly below 10⁻⁸ eV/Å². All cases also require the same numerical bound in the corresponding units for energy, force, raw sum-rule residuals, reciprocal symmetry and mode residuals. The test compares every candidate and every output key, counts missing nonzero blocks, checks unused supercell slots and rejects nonfinite errors. Phase reversal must change the matrix for the multisite structures. The one-site chain has a real, even response, so its negative control is replacement by the Γ result.

## v0.5.0 acceleration checks

Use a separate, unmodified v0.4.0 source distribution or checkout at commit `4a3b935f9734d17338f9928169dab5b5a2ce276f`. The [benchmark](benchmark_release.py) checks its source manifest against the pinned digest before importing the tag in its own package namespace. As with any Python import, only run these commands on a trusted, clean source tree. From the v0.5.0 checkout, with a single CPU and fixed thread counts, run

```bash
export REF=/path/to/mosaic_ifc-0.4.0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
python -m validation.benchmark_release "$REF" --ifc validation/results/mace-dense.ifc.npz
```

The stored IFC benchmark needs only NumPy. Run the build checks separately in the matching backend environments with the checkpoint variables set as above. The three fixtures used with batching are MACE-OMAT-0-medium, NequIP-OAM-**S**-0.1 and the July SevenNet-0 checkpoint. For example, in the MACE environment run

```bash
python -m validation.fast_check mace
python -m validation.benchmark_release "$REF" --backend mace
python -m validation.benchmark_memory "$REF" mace reference
python -m validation.benchmark_memory "$REF" mace batch
```

Repeat using `nequip` and `sevennet` in their environments. The memory command uses Linux process accounting. For TACE run `python -m validation.fast_check tace`. Its Si case checks the folded rows plus the saved v0.4.0 IFCs. It reports incomplete independent image resolution unless a separate matching native projection archive is passed with `--tace-planes`. The independent projection archive used locally is outside this package. The public replay coverage is unchanged.

Each fresh fixture checks available native total-energy derivatives, the complete nonzero block set against the original IFC archive, signed shifts and, for multisite fixtures, wrapping. These commands use local checkpoints and do not retrain the models. To regenerate independent rows use the `validation.check_models` commands above. See [performance](../PERFORMANCE.md) for the exact quantities timed, working memory and limitations.

## v0.5.1 MACE qualification

Use the MACE extra, an unmodified [MACE-OMAT-0-medium file](#mace-and-tace) and the default head. The [raw records](release_051.json) contain both timing series, the independent memory processes, the native checks and the older-model fallback checks. Run these from the v0.5.1 checkout or source distribution with a separate trusted v0.5.0 source tree at `4020726d85608ce9f046e48e4bb7565117e27d90`. The [harness](benchmark_mace.py) verifies the reference manifest before importing the old package under its own name.

```bash
export REF=/path/to/mosaic_ifc-0.5.0
export MACE_CHECKPOINT=/path/to/mace-omat-0-medium.model
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
MOSAIC_TEST_MACE=1 python -m unittest discover -s tests -v
python -m validation.check_mace
python -m validation.benchmark_mace "$REF"
for engine in scalar batch omat; do
  python -m validation.benchmark_mace "$REF" --memory "$engine"
done
```

On a CUDA system, run the additional checks in fresh processes.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m validation.check_mace --device cuda
for structure in la dense; do
  python -m validation.benchmark_mace "$REF" --device cuda --case "$structure"
  for engine in scalar omat; do
    python -m validation.benchmark_mace "$REF" --device cuda --case "$structure" --memory "$engine"
  done
done
```

The packaged [qualification script](check_mace.py) checks the engine actually selected. It separately reloads the native model on CPU and differentiates the total energy for the chain, La₂IrPt and unequal-degree CuSiAl. Expanded Si uses the archived resolving direct rows. Dense Si uses the archived independent skew projections. It compares all resolved blocks and complex matrices, wrapping for multisite structures and archive round trips. Keep each benchmark to one CPU thread and one logical CPU when reproducing the recorded times. Peak RSS uses Linux process accounting. Compare GPU allocation only between the isolated engine processes.

The main series uses three warm-ups per method followed by five trials with alternating order. The first series used one warm-up. Use `--warmups 1` for that protocol. The first timed CUDA call in that series still included substantial initialization. Retain all five observations in both series. The default scalar constructor and the CPU row-batch option remain available without `mace_fast`.
