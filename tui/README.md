# mosaic-tui

A Rust terminal interface for the installed MOSAIC CLI. The TUI
delegates model selection, calculations and SVG/PDF export to MOSAIC.
The native viewer opens plots and saves PNGs without invoking Python.
This terminal also works with MOSAIC 1.0.3, 1.0.2, 1.0.1, 1.0.0, 0.7.6, 0.7.5, 0.7.4, 0.7.3, 0.7.2 and
0.7.2rc2. The selected installation determines which model formats and
device settings are available.

## Installed with MOSAIC

Use Python 3.11 or newer in a Unix terminal. Linux x86-64 and ARM64
wheels include the executable. Automatic band paths, CSV, SVG and PDF
export are included in the default installation.

```sh
python -m pip install --upgrade mosaic-ifc
mosaic tui --example
```

Press **Enter** on **Calculate bands** to save the example CSV and SVG
in `./mosaic-results`. Use `--output-dir DIR` to change that folder. Press **f**
to see full paths and execution details. Changes to the draft keep the previous
result available under **3** until another calculation succeeds.

Use `mosaic-tui path/to/fc.npz` to open an archive or `python -m mosaic tui`
to browse files.

Run `mosaic setup ~/models` once. On the folder screen, press **d** to
change the folder and **s** to save it. Choose a model to use its environment.
If one is missing, **Set up and use** installs its packages in a separate
venv and continues to **Build settings**. Press **l** for the install log.

Use **e** for a manual override and enter `auto` to restore selection.
Starting with `--python` or `--mosaic` pins a specific installation for
the session. [Existing environments](../docs/models.md#model-environments)

Leave **Acceleration** on **auto**. The terminal shows **Optimization**
when an eligible MACE or NequIP calculation can use one of the optimized
methods. Press **f** for details. After the build, this field describes
the saved result even if the plan changed.

## Choose a device

The terminal queries the selected installation through `mosaic devices --json`.
It prefers the first visible CUDA device for model construction, bands and
single q points, subject to the solver's size and hardware limits. Meshes use
CPU. Use **← →** on **Build device** or **Analysis device** to change the
selection. With one visible GPU you should see **cuda:0** and its name.
The analysis **auto** option lets MOSAIC use CPU for smaller workloads.

Choose the GPU in **Build device**. Leave **Acceleration** on **auto**
to allow ordinary PyTorch on that GPU when the specialized kernels do
not support the model. **CUDA kernels only** requires those kernels.

When only CPU is available, press **Enter** on the device field to see why.
Use **e** to choose a different environment. In a shell, run `mosaic devices`
to check your installation. An older CLI without device discovery starts on
CPU. Press **Enter** on the device field to enter a device manually, or
install the matching version to enable detection.

## Standalone Rust build

Use a Unix terminal, preferably 80×24 or larger. To build from this directory,
use Rust and Cargo (tested on 1.93.1).

```sh
cargo build --release --locked -j 1
./target/release/mosaic-tui --example
```

The standalone Rust binary defaults to `mosaic` on PATH. To use a local
wheel in a new environment, set `WHEEL` to its absolute path.

```sh
python3.12 -m venv .reader
.reader/bin/python -m pip install "$WHEEL"
./target/release/mosaic-tui --python .reader/bin/python --example
./target/release/mosaic-tui --mosaic .reader/bin/mosaic "path with spaces/fc.npz"
```

For construction, select a separate environment with the model runtime.

```sh
./target/release/mosaic-tui --mosaic /path/to/model-env/bin/mosaic \
    --structure cell.extxyz --model-dir /path/to/local/models
```

1. **Scan model folder** lists models in the folder and its subfolders,
   groups identical copies and checks for missing packages. Choose one
   model to open **Build settings**. The folder defaults to
   `MOSAIC_MODEL_DIR`, then to MOSAIC's own default.
2. For multi-head MACE fits, use **←** and **→** on **Energy head** or
   click the arrows. **Enter** cycles forward. **Tab** moves to the plan button.
   Single-head fits use their only head. If the names are missing from the
   inventory, leave the field blank to check at load time. Older CLI versions
   may require typing the name. Press **i** for the format and any missing
   inputs. For bare weights, enter the original
   **JSON config** or a matching **Template**. Clear an entry with Ctrl+U
   and Enter to switch between them. Legacy NequIP weights need an unfrozen
   deployment from the same training setup.
3. Press **Enter** on **Load model and plan**. This loads the selected files
   directly. There is no checksum to enter for a model or template. Only
   open files you trust, since some formats can run code. Browsing a folder
   never runs model code.
4. Review the forecast and select **Build IFCs**. If an input changed since
   planning, rescan and make a new plan first.
5. **Go to Phonons** keeps the saved file selected. A new analysis starts on
   request. The analysis device is independent. Mesh FFTs always use CPU.

## Controls

| Key | Action |
| --- | --- |
| 1, 2, 3 | Setup, Phonons, Results |
| Tab, Shift+Tab | Next or previous section |
| ↑ ↓, ← → | Browse rows or change choices |
| Enter, Esc | Activate the focused control or go back |
| o, t, b in Setup | Paste a file path, prepare the example, start from a structure |
| /, d, r, i | Filter files or models, change model folder, rescan, view model details |
| p, a in Phonons | Edit band path, q or mesh, open advanced settings |
| s, v, g in Results | Samples, available inline figure, one-based row |
| ← →, ↑ ↓ in Samples | Browse q samples and scroll frequency ranks |
| p in Results | Edit input or explicitly reuse its IFC file |
| o in Results | Enlarge the image or use the displayed fallback |
| n, x | Save the full SVG as PNG, open the original on a graphical desktop |
| +, −, arrows, 0 in the viewer | Zoom in, zoom out, pan, fit the image |
| f, l, e, ? | Files and details, log, change environment, help |
| Esc during work | Ask to cancel. Select the named stop action to confirm. |
| q | Quit |

In a field, typing replaces the initial selection. Use arrows to edit it,
Ctrl+U to clear, Enter to apply and Esc to discard. Hold off on pressing Enter
until a new action is in focus. Repeated Enter events across job transitions
are suppressed briefly. Clickable controls use the same actions. Use
`--no-mouse` for normal terminal text selection.

An example manual path is `GAMMA:0,0,0 X:.5,0,0 | Y:0,.5,-.5 GAMMA:0,0,0`.
The vertical bar is a jump. Distances can repeat at jumps and connected
endpoints. All CSV rows are retained. Frequencies are signed THz sorted at
each q. A rank can change modes at a crossing. Negative frequencies indicate
imaginary modes. The bundled La₂IrPt structure is unrelaxed.

## Display and files

Press **o** or click the preview to open the full-screen image. Use **+**
and **−** to zoom up to 400%, the arrow keys to pan, **0** to fit and
**Esc** to return. Opening the image from Samples preserves the selected
row and precision. To reopen a plot, select it in Setup or supply its path.

```sh
mosaic tui mosaic-results/demo.svg
mosaic tui mosaic-results/demo.png
```

The viewer renders SVG paths with resvg and sends a PNG through the terminal
after a positive Kitty graphics reply. This works over SSH without a remote
desktop, GPU or shared filesystem. If SSH omits pixel sizes the app asks for
the cell size, then falls back to a placement in rows and columns. Use
`--no-images` to disable queries and inline images entirely. Multiplexers,
unconfirmed terminals and PDF results start in Samples.

Press **n** in Results or while viewing an SVG to save the **entire** plot
as a lossless PNG, 1,920 pixels on the longer edge. This works without
graphics support. With a headless or remote text terminal, **o** in Results
also saves the PNG. The saved path is shown after export and under **f**.
The file stays beside the SVG on the host running MOSAIC. A repeated save
uses a new name such as `demo-02.png`. On a graphical desktop, **x** opens
the original in the system viewer. Linux uses `xdg-open` or `gio open` and
macOS uses `open`. Remote desktop launches require
confirmation. PDF files require an external viewer.

Use self-contained MOSAIC SVGs with labels converted to paths or static
PNGs up to 4,096 pixels per side. The input size limit is 16 MiB. The SVG
viewer has no font or external resource loader and rejects text, scripts,
embedded images, filters and patterns. The native viewer does not need
the original IFCs, a model or a plotting environment.

Outputs are staged in a private subdirectory of the selected folder, then
published without replacement. The destination filesystem must support hard
links. File paths must be UTF-8. The current run's CSV is held in memory,
so large meshes require additional RAM. This version keeps results in the
session and leaves saved files on disk. It does not maintain a history database.

## Test

From this directory, run the fixture and view tests with `cargo test --locked`.
The optional installation test uses a standard MOSAIC installation.
Set `MOSAIC_TEST_CSV` to a reference CSV for an exact comparison on the same stack.

```sh
MOSAIC_TEST_BIN="$PWD/.reader/bin/mosaic" cargo test --locked -- --include-ignored
```

The pseudo-terminal tests use Python 3 and pyte. They save outputs inside a
temporary directory. To exercise missing dependency recovery, supply a
separate Python environment with MOSAIC and NumPy only, followed by a
standard MOSAIC executable. This check also simulates a failed and an
unresponsive child process.

```sh
python3 -m venv .testing
.testing/bin/python -m pip install pyte
.testing/bin/python tests/smoke.py target/release/mosaic-tui .reader/bin/mosaic
.testing/bin/python tests/graphics.py target/release/mosaic-tui .reader/bin/mosaic
.testing/bin/python tests/model_flow.py target/release/mosaic-tui
.testing/bin/python tests/devices.py target/release/mosaic-tui
.testing/bin/python tests/recovery.py target/release/mosaic-tui /path/to/minimal/bin/python .reader/bin/mosaic
.testing/bin/python tests/installed.py /path/to/installed/venv
```

The last check launches all three entry points without activating the
environment, with an unrelated `mosaic` on PATH and a conflicting local
`mosaic.py`. It checks the installed versions and calculates the example
dispersion through `mosaic tui`, checking the 287-row CSV and the SVG.
Supply `--reference /path/to/demo.csv` to compare CSV files byte for byte.

The JSON records under `tests/fixtures` were captured with the MOSAIC
0.7.2rc2 CLI. They are used only during testing.

## Refresh a release checkout

The prebuilt Linux executables are part of Git and the source archive. Each
platform wheel carries one executable. When changing Rust sources, regenerate
the binaries and checksums on Linux with Rust 1.93.1 and GNU readelf. Review
`NOTICES.txt` when dependencies change.

```sh
rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
python prepare.py
sha256sum -c prebuilt/SHA256SUMS
cd ..
python -m build
```

To test a native source build directly, use
`MOSAIC_TUI_FROM_SOURCE=1 python -m pip install .` from the repository root.
Other POSIX targets build through Cargo. The current TUI uses Unix process
groups and terminal APIs. On Windows use a Linux environment such as WSL.
