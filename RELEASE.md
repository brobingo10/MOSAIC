# MOSAIC v0.6.1 — Backend and differentiation refactor

This maintenance release separates checkpoint restoration, model adapters, engine selection and differentiation. Planning and building now share the same selection logic. The public API, supported models, named defaults, checkpoint trust rules and `mosaic.ifc/1` archive format remain unchanged.

## Validation against v0.6.0

All 96 existing tests and three new engine selection tests passed across 11 environments. The 20 paired CPU and CUDA cases retained their engine choices and batching. Maximum absolute IFC differences were 1.78 × 10⁻¹⁵ eV/Å² on CPU and 2.66 × 10⁻¹⁴ eV/Å² on CUDA. Median runtime changes were within 0.2% on both devices. Peak CUDA tensor allocations matched in every case.

See the [full comparison](https://github.com/brobingo10/MOSAIC/blob/v0.6.1/validation/REFACTOR.md) for per-case timings, memory usage, reproduction steps and limitations.

## Downloads

The wheel contains the library and CLI. The source archive includes tests, examples and validation drivers. The validation JSON contains the paired measurements. Verify the three downloads with `sha256sum -c SHA256SUMS-0.6.1`. Model weights are separate.

[Usage](https://github.com/brobingo10/MOSAIC/blob/v0.6.1/README.md) · [Compatibility](https://github.com/brobingo10/MOSAIC/blob/v0.6.1/COMPATIBILITY.md) · [Adapter guide](https://github.com/brobingo10/MOSAIC/blob/v0.6.1/FORMAT.md#adding-a-trained-adapter-or-differentiation-strategy) · [Changes since v0.6.0](https://github.com/brobingo10/MOSAIC/compare/v0.6.0...v0.6.1)
