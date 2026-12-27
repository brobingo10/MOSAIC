# MOSAIC 0.7.0

MOSAIC v0.7.0 adds automatic acceleration for eligible force-constant
calculations, new CUDA engines and a cache for repeated local edits.
The NumPy solver, version 1 IFC archive and checkpoint authorization
rules are unchanged. CPU remains the default device.

## Getting started

Use the [five-minute quickstart](README.md#five-minute-quickstart) for a
NumPy-only example. The [installation guide](INSTALL.md) and [silicon
notebook](examples/silicon.ipynb) take a trained CHGNet model through IFC
construction, a dispersion and an 8 × 8 × 8 mesh.

## Using and upgrading MOSAIC

- Named MACE, NequIP and SevenNet loads now request the automatic engine
  by default, just like detection. For the previous named default use
  `engine="projected"` or `--engine projected`. The same family and
  options with `acceleration="off"` retain v0.6.1 selection. Explicit
  engines, manual row batches, the legacy MACE switch and low-level
  constructors retain their behavior. Different FP64 summation orders
  can change the last digits. Memory and timing can also change.
- `mosaic backends` lists extras and local versions without importing model
  packages. `mosaic example` copies the included MACE La₂IrPt table.
  Use `--summary` on plan, build, inspect and validate. The default JSON
  and phonon CSV interfaces remain available.
- Python accepts single-frame structure files alongside ASE and Crystal
  objects. New full-build plans and archives record device, effective
  engine request, selected engine and acceleration status. Use
  `mosaic.execution_summary` to read them. [Compatibility details](ACCELERATION.md#changes-from-rc1-and-v061)
  include fallback and weight-free planning behavior.

## Accelerated calculations

- Automatic engines can reduce exact periodic repetitions and certified
  point actions. Qualified native programs share geometry derivatives,
  reuse affine maps, pack angular channels or reduce scalar fields.
- Eligible CUDA builds plan buffer sizes and fuse transport with
  image accumulation. `mosaic.gpu.Spectrum` offers signed FP64
  frequencies without storing device state in IFCs.
- `mosaic.incremental.IFCCache` enables repeated local edits explicitly.
  Verified attachment checks a fresh full calculation. A complete
  rebuild remains available on preflight refusal.

Existing model paths and archived tables need no conversion. The wheel includes the
CUDA sources. Model weights and environment-specific binaries are
excluded. Install the optional dependencies appropriate to each model.

## Qualification boundary

The following measurements are from 0.7.0rc1. On the tested host,
exact CHGNet reduction reached 7.56× on one symmetric cell.
The matched full CUDA comparisons gave 1.24–2.01×
on distorted silicon. Some original-engine fallbacks were slightly
slower. TACE used more GPU memory. Three verified cache edits did not
recover attachment cost on the measured examples. Timing results and
admission depend on architecture, graph size, symmetry, precision,
warmup and available memory.

Representative graph rows, two-sided products, masked aggregate reuse,
GPU incremental execution and forced spectral configurations outside
the measured range remain experimental. There is no automatic combined
symmetry, masked-root and fused CUDA calculation. New weights, versions
or device types need fresh qualification. Only one physical RTX 5090
was idle for these comparisons. Multi-GPU execution was not evaluated.

## Downloads

The [GitHub release](https://github.com/brobingo10/MOSAIC/releases/tag/v0.7.0)
includes a wheel, a source distribution and validation data. To verify
these three files, download them with `SHA256SUMS-0.7.0` into one folder
and run `sha256sum -c SHA256SUMS-0.7.0` there. The validation JSON separates
the final CPU checks from the earlier paired measurements.

[Execution controls](ACCELERATION.md) · [Derivations](DERIVATIONS.md) ·
[Compatibility](COMPATIBILITY.md) · [Measurements](PERFORMANCE.md) ·
[Reproduction](validation/RELEASE_070.md) · [Changelog](CHANGELOG.md)
