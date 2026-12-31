# Release notes

## 1.0.4 · 2027-01-01

- Save a model folder with `mosaic setup PATH` or **s** on the terminal folder screen.
- Model commands and the terminal reuse matching Python environments. Setup
  can install missing packages in an isolated venv on request.

## 1.0.3 · 2027-01-01

- Eligible CPU and CUDA builds use the selected MACE head, including
  residual models without ZBL. CUDA also supports fixed SevenNet modalities.
- Receiver planning checks both index formats against the available memory.
  Exact lattice reduction can recover a sheared cell with its original image labels.
- TACE and TECE accept a neighbor limit when the full graph fits. Incremental
  builds use the model's CUDA device and restore the caller's device.

## 1.0.2 · 2027-01-01

- Choose a MACE energy head directly in **Build settings** with **←** and **→**.
  This also works when the model reports its heads only after loading.
- **Rescan folder** refreshes the model list. Scanning never loads weights.

## 1.0.1 · 2027-01-01

- Choose a MACE energy head in the terminal before planning. Changing
  the selection requires a fresh plan. Single-head fits still work automatically.
- Inspect saved names in model order with `mosaic models info ID` or
  `mosaic.identify(path)`. Some fits require a trusted load to list heads.
  See [model selection](docs/models.md#choose-a-mace-energy-head).

## 1.0.0 · 2026-12-31

- Reuse saved `mosaic.ifc/1` tables with the existing Python, CLI and
  terminal workflows. JSON commands retain `mosaic.cli/1`.
- Automatic CPU and CUDA planning checks the loaded operators, signed
  images, device and workspace. Eligible SevenNet fits can now use the
  same receiver optimizations as NequIP. Check the build report for the
  selected method and any fallback.
- Near Γ, tiny FP64 differences can change the sign of a translational
  frequency. Signed differences exceeded 2 MHz in stress tests.
  MOSAIC keeps negative frequencies and applies no acoustic correction.

- Automatic CPU builds can use the MACE derivative split, grouped sites,
  signed symmetry and NequIP fused scatter at any PyTorch thread count.
  The optional C kernels can share PyTorch's GNU OpenMP runtime. Rebuild
  the library when upgrading a source checkout.
- Plans for these methods report the configured `cpu_threads`. Builds with
  native contractions also report the largest team used in `native_threads`.
  Overlapping FP64 builds share the temporary default dtype and restore it
  after the last call.

## 0.7.6 · 2026-12-31

- Load your own fits and templates from the terminal without typing a
  checksum. Scanning never executes a checkpoint. If an input changes,
  make a fresh plan. Only load models and templates you trust.
- Choose among the CUDA devices visible to the selected interpreter.
  The terminal prefers CUDA for eligible calculations. Use `mosaic devices`
  or `mosaic.device_info()` to inspect the runtime. Scripts keep their CPU
  defaults and can request automatic model placement with `--device auto`
  or `device="auto"`.
- Open saved SVG and PNG plots, zoom and pan in Kitty-compatible terminals,
  and export a full PNG with **n** even in a text-only SSH session.
- Automatic planning can reuse exact symmetries or split derivatives for
  eligible MACE fits and combine NequIP message accumulation. Both CPU
  and supported CUDA paths use FP64. Plans and build reports identify
  the selected optimization. Explicit acceleration choices are unchanged.
- Linux x86-64 and AArch64 wheels include the terminal and optional C11
  kernels. Source installations can use the portable paths without a
  compatible C compiler. Existing IFC archives remain readable.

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
