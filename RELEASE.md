# MOSAIC v0.6.0 · Automatic MLIP compatibility

MOSAIC can identify a local model by content, restore it in its native environment and choose a differentiation engine for the model and periodic structure. Export a checked FP64 program once to reuse it in a common PyTorch environment. Existing `mosaic.ifc/1` files remain compatible with the NumPy solver.

## Getting started

Install the wheel for the solver. Use the matching [native extra](https://github.com/brobingo10/MOSAIC/blob/v0.6.0/COMPATIBILITY.md#native-compatibility) for model loading. The following commands use an independently trusted SHA-256.

```bash
mosaic identify "$MODEL_FILE"
mosaic plan crystal.extxyz --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256"
mosaic validate crystal.extxyz --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256" --save checked.ifc.npz
mosaic convert-model portable.pt --checkpoint "$MODEL_FILE" --sha256 "$TRUSTED_SHA256" --check crystal.extxyz
```

- Added local Allegro, SchNet, CHGNet, MatterSim, TECE and Prophet variants, plus graph and receiver interfaces for custom PyTorch energies.
- Extended loading to supported training dictionaries, live modules, templates, safetensors, model directories, sharded indexes and reconstructible native programs.
- Added automatic selection of translated graphs, grouped receivers, affine edge derivatives, polynomial MACE products and shared derivatives for atom, bond and angle updates. Explicit v0.5.1 backend names keep their previous defaults. Use `--engine auto` with an explicit name to opt into planning.

## Numerical checks and speed

The CPU and CUDA study covers **52 resolved cases and 220,943 distinct ordered blocks**. The largest block component error against independently differentiated energies was **4.73 × 10⁻¹² eV/Å²**. The study also checked 32 generated MACE variants per device, 27 portable exports and 47 reload cases per device. A final comparison of the 50 affected affine calculations against stored tables stayed below 1.80 × 10⁻¹³ eV/Å².

On four-atom La₂IrPt, MACE-MP-0 small and the two MACE-MH models built complete tables **12.9–17.8× faster on one CPU core** and **20.1–22.3× faster on CUDA** than the fastest measured v0.5.1 settings for each. The existing tuned OMAT path was essentially unchanged. Warm medians use seven measured rounds on a Threadripper PRO 9955WX and an RTX 5090. Loading and conversion are excluded. The [performance report](https://github.com/brobingo10/MOSAIC/blob/v0.6.0/PERFORMANCE.md) separates earlier edge timings from the final optimization.

## Limitations and downloads

The model must provide a deterministic, twice-differentiable local energy with known species, cutoffs and units. Bare weights can need a constructor or template. Choose ambiguous heads and modalities explicitly. Long-range terms, global attention and inference binaries that discarded required derivatives are outside this contract. Only load trusted artifacts. Model weights are separate downloads. Large translated graphs can increase GPU memory use, and portable programs can be slower than native kernels. Numerical agreement tests the derivative implementation, with predictive accuracy determined by the fitted model.

The wheel contains the library and CLI. The source distribution also contains the examples, tests, raw numerical references and benchmark drivers. The validation JSON combines the three measurement reports and their summary. Check the three downloads with `SHA256SUMS-0.6.0`.

[Usage](https://github.com/brobingo10/MOSAIC/blob/v0.6.0/README.md) · [Supported models](https://github.com/brobingo10/MOSAIC/blob/v0.6.0/COMPATIBILITY.md) · [Reproduction](https://github.com/brobingo10/MOSAIC/blob/v0.6.0/validation/README.md) · [Changelog](https://github.com/brobingo10/MOSAIC/blob/v0.6.0/CHANGELOG.md) · [Changes since v0.5.1](https://github.com/brobingo10/MOSAIC/compare/v0.5.1...v0.6.0)
