# MOSAIC v0.5.0

**Local candidate prepared for owner review.** This intermediate release focuses on exact CPU operations for existing models.

### What changes

* Arbitrary-wave evaluation uses packed real operands and a reusable phase buffer for every backend. Existing archives benefit immediately.
* MACE, NequIP and SevenNet accept an explicit CPU derivative batch through the Python API, `build` and `validate`. Choose it when extra working memory is available and the model supports batched second backward calls.
* The [mathematical description](FORMAT.md#exact-operations-in-v050), [measurements](PERFORMANCE.md) and [reproduction guide](validation/README.md) cover the new operations.

### Upgrading

Existing scalar calls, `--tile`, model pins and `mosaic.ifc/1` archives remain compatible. No conversion or checkpoint change is required. Remove `row_batch` to return to scalar construction. Do not supply it to TACE or a CUDA device. The native and legacy TACE conventions still select different numerical targets. Keep the convention fixed for comparisons.

FP64 results can differ in the last digits, particularly near zero-frequency modes. The numerical checks concern derivatives of the tested energy models. Physical phonon accuracy depends on the model, geometry and any additional physics.

### Deferred research

The release excludes checkpoint-specific accelerator kernels, experimental eigensolvers, reconstruction and support-selection prototypes. It makes no general speed claim over streamed differentiation, direct reciprocal response or converged finite displacement. It adds no new model families or approximate cutoffs.
