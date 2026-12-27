# Unreleased

- Base CPU, CUDA and incremental eligibility on the restored architecture, operator layouts and resources. Compatible private models can now take the same paths as the published examples.
- Accept compatible TACE fits with an independently trusted digest and weights-only restoration. Preserve tensor values, including FP64 readouts and each layer's angular coefficients.
- Track the actual MACE first-product width in the cache and support per-type NequIP sender normalization in CUDA transport.
- See [compatibility limits](ACCELERATION.md#qualified-scope) and [regression checks](validation/GENERALIZATION.md).

# MOSAIC v0.7.0

- Enabled automatic planning for named MACE, NequIP and SevenNet loads. [Compatibility settings](ACCELERATION.md#changes-from-rc1-and-v061) cover previous defaults, explicit engines, manual batching and the MACE fast switch.
- Added `mosaic example`, `mosaic backends`, concise execution summaries, clearer errors and consistent single-frame structure paths in Python. Retained checkpoint authorization and the v1 IFC archive.
- Added [installation instructions](INSTALL.md), [workflow recipes](GUIDE.md), a [trained CHGNet tutorial](examples/silicon.ipynb), a script and [first-use tests](tests/test_usability.py).
- Added exact species translation covers, certified point actions, joint local derivatives, affine sender reuse, angular compression and invariant field reduction.
- Added CUDA scheduling, bounded return buffers, fused transport and signed image accumulation. Added a separate FP64 eigenvalue consumer.
- Added opt-in `IFCCache` with stable identities, private anchors, explicit invalidation, bounded derivative payloads, strict admission and full-build fallback.
- Added `acceleration`, `workspace_bytes` and `host_table_limit` to the loader and corresponding CLI controls. Use `acceleration="off"` with the same options to reproduce v0.6.1 engine selection.
- Added [API guidance](ACCELERATION.md), [derivations](DERIVATIONS.md), regression controls, [paired benchmarks](validation/RELEASE_070.md) and [scope limits](RELEASE.md).

# MOSAIC v0.6.1

- Centralized adapter registration and option ownership. Separated checkpoint restoration from model preparation.
- Unified engine selection for planning and building. Shared derivative and IFC assembly code across engines while retaining the specialized TACE and MACE paths.
- Preserved the public API, named engine defaults, checkpoint trust rules and archive format. Added [selection tests](tests/test_strategy.py) and a [paired CPU and CUDA regression report](validation/REFACTOR.md).

# MOSAIC v0.6.0

- Added automatic identification and loading by file contents, live module or state dictionary. The CLI adds `identify` and `convert-model` and extends `describe`. Unknown files require an independently trusted digest or explicit trust. Native loaders check a private snapshot.
- Expanded native compatibility to local Allegro, SchNet, CHGNet, MatterSim, TECE and Prophet variants. Added a [PyTorch graph and receiver interface](COMPATIBILITY.md#local-pytorch-models) for custom local energies.
- Added strict restoration from supported training dictionaries, templates, reconstruction metadata, safetensors, model directories and sharded indexes. Conversion to portable FP64 programs supports a common graph environment and optional image-by-image checks.
- Added automatic engine selection, translated graphs, grouped receivers, affine edge derivatives, polynomial MACE products and shared atom, bond and angle derivatives. Plans and saved tables include dispatch and model provenance.
- Preserved the explicit v0.5.1 native defaults, the pinned TACE precision conventions and the `mosaic.ifc/1` solver contract. The automatic path selects the MACE-OMAT specialization when eligible.
- Added [CPU and CUDA evidence](PERFORMANCE.md), [raw reference arrays and replay instructions](validation/README.md) and [known limitations](COMPATIBILITY.md#numerical-and-operational-limits). Model weights remain separate.

# MOSAIC v0.5.1

- Added opt-in `mace_fast=True` and `--mace-fast` for the pinned MACE-OMAT-0-medium default head. CPU and CUDA use specialized FP64 bond derivatives.
- Added explicit eligibility checks and fallback provenance. Other supported MACE configurations retain generic construction. The default, checkpoint trust rules and archive format are unchanged.
- Added product and fallback tests, native image comparisons, paired time measurements and separate peak memory checks against v0.5.0. See [performance](PERFORMANCE.md).

# MOSAIC v0.5.0

- `IFCs.hessian` packs phase components for dense matrix multiplication, reuses its private exponential buffer and fills one complex output. Mass weighting scales that fresh result in place. This applies to all backends.
- Added CPU-only `row_batch` and `--row-batch` for MACE, NequIP and SevenNet. Scalar construction stays the default. The TACE kernel is unchanged.
- Added numerical regression tests and reproducible paired benchmarks. See [results](PERFORMANCE.md) and [v0.5.0 release notes](https://github.com/brobingo10/MOSAIC/blob/v0.5.0/RELEASE.md).
- Retained the archive format, signed frequencies, positive phase, mass conversion, checkpoint identities, default heads and native versus legacy conventions.

# MOSAIC v0.4.0 — Multi-MLIP support and independently validated image-resolved force constants

This release adds MACE, NequIP and SevenNet to the existing TACE-OAM-L calculator. The [Python and command-line guide](README.md) covers personal checkpoints, native model snapshots and examples using the included data.

## Scientific scope

- The trained adapters preserve ordered atom pairs and integer translations through local message passing. MACE, NequIP and SevenNet share a projected second-derivative implementation. TACE retains its specialized kernel. All four use the original [`mosaic.ifc/1` format](FORMAT.md) and NumPy solver.
- The public `validate` command checks MACE, NequIP and SevenNet results against derivatives of complete native energies. The [reproduction guide](validation/README.md) also includes separate TACE checks. Model selection and validation require the corresponding backend environment.
- The [study](REPORT.md) includes 37 reference sets, three fits made from scratch and 13,486 uniquely counted ordered 3 × 3 blocks across 31 resolved cases. The largest measured FP64 component error was 4.99 × 10⁻¹³ eV/Å². The folded-only TACE Si control is excluded from that count.
- Support is limited to the specified local architectures and energy terms. Model weights are distributed separately. The measurements concern derivative accuracy on the tested CPU configurations.

## Migration from 0.1

The TACE-OAM-L default now promotes the stored angular buffers to FP64. The previous convention regenerated 124 Wigner-3j buffers and used different scalar promotion. The maximum difference between the conventions on La₂IrPt was 2.12 × 10⁻⁸ eV/Å². Select `--convention legacy` or `convention="legacy"` to reproduce 0.1. The original `examples/la.ifc.npz` remains available. `examples/la.tace.ifc.npz` uses the native convention. Existing IFCs need no conversion.

## Research baseline and release preparation

The parent of the release commit preserves the shared research snapshot. Its `SHA256SUMS` lists 164 files. The manifest itself is the 165th file.

| Identifier | Value |
|---|---|
| Git tree | `57a963ba6aecb5c06089011c79a41450b5f01d51` |
| SHA-256 of the baseline manifest | `429d2630a029d32a42bc1f70023837d1adebb528691dc17ffc2c4888c5141fb8` |

In a full Git checkout with the release tag, inspect the parent and compare the two snapshots with

```bash
git show -s --format='%H %T' 'v0.4.0^'
git show 'v0.4.0^:SHA256SUMS' | sha256sum
git diff --stat 'v0.4.0^' v0.4.0
```

The release has its own [manifest](SHA256SUMS). Release preparation updated the installation and validation instructions, release metadata, archive-import descriptions and packaging checks. It made the older mesh and Phonopy replay usable without an external data directory. The public example commands use relative paths and self-contained synthetic fits. Plotting commands write to new files so the supplied figures remain intact. A regression check covers the reported case and block counts.

The trained energy calculations, image derivative engine, solver equations, file schema and archived numerical results are unchanged from the baseline. See the Git diff for the complete file-level record.
