# MOSAIC v0.5.1

This version adds an opt-in FP64 bond response for the pinned MACE-OMAT-0-medium default head. It constructs a complete reusable image-resolved IFC table. The default behavior, other trained backends and archive format remain unchanged.

## Using the fast path

Pass `mace_fast=True` to the MACE loader or use `--mace-fast` on `mosaic build` and `mosaic validate`. See the [Python and CLI examples](README.md#mace-bond-response). The implementation checks model identity and support before dispatch. Other valid MACE inputs use the ordinary builder and record a reason. Internal numerical failures propagate to the caller.

## Evidence and limits

The [comparison with v0.5.0](PERFORMANCE.md) covers La₂IrPt on CPU and CUDA and dense Si on CUDA. Timing excludes model loading. GPU acceleration can increase peak memory. The [derivation](FORMAT.md#bond-derivatives-for-mace-omat) and [reproduction guide](validation/README.md#v051-mace-qualification) document the exact assumptions and the native derivative checks.

Speedups apply to the specified workloads, checkpoints and hardware. Independent numerical checks establish agreement with the trained energy. Physical accuracy depends on that energy and the material. No general comparison against displacement methods or competing solvers is implied.
