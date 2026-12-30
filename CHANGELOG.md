# Release notes

## 0.7.5 · 2026-12-30

- Identify legacy NequIP deployments, earlier layer names in tensor checkpoints
  and NequIP NPZ containers from metadata. Supported unfrozen NequIP 0.5 and
  0.6 graphs can run directly or supply a matching template. The NPZ family
  is recognized for diagnosis only.
- Load authorized native MACE models on CPU even when e3nn embedded CUDA
  storages. Preserve each saved neighbor average before promoting the model
  to double precision and moving it to the requested device.
- Distinguish missing architectures from unsupported exports. The model
  inventory, CLI and Python API expose the same reasons. The terminal accepts
  an original JSON constructor or a separately authorized template.
- Limit probes to data and use restricted PyTorch loading for tensor
  checkpoints. Retain compatibility with legacy SevenNet numeric metadata.
  Existing trust pins, IFC archives and the CLI JSON schema are unchanged.

## 0.7.4 · 2026-12-30

- Recognize older compiled MACE exports with JSON stored under a YAML
  filename. Restore each layer's saved neighbor normalization and check the
  order of energy heads. Model discovery and loading now use the same
  configuration reader.

## 0.7.3 · 2026-12-29

- Run `pip install mosaic-ifc` and `mosaic tui --example` to calculate
  a labeled dispersion and save CSV and SVG files. SeeK-path, spglib and
  Matplotlib now install by default, including support for PDF export.
- Existing `[bands]` and `[plots]` install commands still work. The model
  runtimes and CUDA support remain optional.

## 0.7.2 · 2026-12-29

- Open the bundled terminal with `mosaic tui` or `mosaic-tui`. Both launch
  MOSAIC in the environment containing the command. Linux x86-64 and ARM64
  installs include a prebuilt executable.
- Install `mosaic-ifc` for the NumPy reader. Run `mosaic example demo.npz`
  offline. Add `bands,plots` for automatic labeled CSV, PDF and SVG paths.
  Manual paths keep the original reciprocal basis and all signed modes.
- Discover local models with `models list` and `models info`. Discovery
  grants no permission to load. Plan and build distinguish predicted and
  actual engines, selections and fallback reasons.
- Build unconstrained IFCs from supported live ASE calculators using
  `mosaic.from_ase`. Live state and checkpoint file digests are distinct.
- Request `--json` on the four model commands, `bands` or `phonons` for
  one `mosaic.cli/1` response. Existing text and CSV interfaces remain.
- Reuse a saved table with CPU (default), automatic selection or explicit
  CUDA. `PreparedSpectrum` supports repeated device calls. Mesh FFTs remain
  on CPU. Very soft frequencies can differ across FP64 solvers.
- The MatterSim profile aligns torch, torchvision and torchaudio versions.
  Install the matching CPU builds together when using CPU-only PyTorch.
- The `tace` extra pins the indexed TACE 0.2.0 package. The `prophet` extra
  supplies runtime prerequisites and requires a separate pinned source
  install. See the README. The IFC file format is unchanged.

### Spectrum and cutoff fixes

`Spectrum.values()` now puts nearly equal eigenvalues in exact order when
cuSOLVER returns them a few FP64 steps apart in reverse order. The repair
preserves signs and multiplicities, including modes near zero. Nonfinite
values, larger inversions and solver errors still raise exceptions.

Cutoff errors now identify an atom pair and periodic image, its distance,
the applicable cutoff and the absolute gap. The fixed-graph rejection
threshold remains 10⁻⁸ Å.
