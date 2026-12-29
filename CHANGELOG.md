# Release notes

## 0.7.2 (unreleased)

`Spectrum.values()` now puts nearly equal eigenvalues in exact order when
cuSOLVER returns them a few FP64 steps apart in reverse order. The repair
preserves signs and multiplicities, including modes near zero. Nonfinite
values, larger inversions and solver errors still raise exceptions.

Cutoff errors now identify an atom pair and periodic image, its distance,
the applicable cutoff and the absolute gap. The fixed-graph rejection
threshold remains 10⁻⁸ Å.
