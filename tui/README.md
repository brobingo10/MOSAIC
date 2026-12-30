# mosaic-tui

A Rust terminal interface for the installed MOSAIC 0.7.5 CLI. The TUI
delegates model selection, calculations and figure export to MOSAIC.
It does not install packages or fetch models.
You can still switch to a 0.7.4, 0.7.3, 0.7.2 or 0.7.2rc2 environment.
Select a 0.7.5 environment to use the new model formats and settings.

## Installed with MOSAIC

Use Python 3.11 or newer in a Unix terminal. Linux x86-64 and ARM64
wheels include the executable. Automatic band paths, CSV, SVG and PDF
export are included in the default installation.

```sh
pip install mosaic-ifc
mosaic tui --example
```

Press **Enter** on **Calculate bands** to save the example CSV and SVG
in `./mosaic-results`. Use `--output-dir DIR` to change that folder. Press **f**
to see full paths and execution details. Changes to the draft keep the previous
result available under **3** until another calculation succeeds.

Use `mosaic-tui path/to/fc.npz` to open an archive or `python -m mosaic tui`
to browse files. To install from a checkout, run `python -m pip install .`
at the repository root.

The launcher passes its own Python executable to the native program.
It works by absolute path without activation and ignores other commands on
`PATH`. Use `--mosaic` or `--python` to override that choice for a session.
For model calculations install the model runtime in the same environment,
or change environments with **e** before planning.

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

1. Scan the folder and choose a model. The folder defaults to
   `MOSAIC_MODEL_DIR`, then to MOSAIC's own default.
2. Set applicable variants and the build device. A private model needs a
   SHA-256 obtained independently from its provider. Listing a digest grants
   no authorization. Loading a model can run code.
   Press **i** to inspect the format, architecture and any missing inputs.
   For bare weights, enter the original **JSON config** or a matching native
   **Template**. A private template needs its own **Template pin**. The
   model pin does not authorize it. Clear the current path with Ctrl+U and
   Enter to switch inputs. Legacy NequIP weights require an unfrozen
   deployment from the same training setup. Unsupported exports remain
   visible with the reason they cannot run.
3. Choose **Load model and plan the build**. Review the estimated storage,
   device, engine and fallback reason. Only **Build IFCs** starts construction.
4. **Go to Phonons** keeps the saved file selected. A new analysis starts on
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
| p, o in Results | Edit input or explicitly reuse its IFC file, open the saved figure |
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

Kitty with known cell dimensions and a positive graphics probe can show the
backend SVG. The app rasterizes its paths with resvg and transmits pixels
directly. Multiplexers, unknown terminals, PDF and `--no-images` use numeric
samples. The figure stays on the machine that ran MOSAIC. Opening it uses
`xdg-open` on Linux or `open` on macOS and asks for confirmation in detected
SSH sessions.

Outputs are staged in a private subdirectory of the selected folder, then
published without replacement. The destination filesystem must support hard
links. File paths must be UTF-8. The current run's CSV is held in memory,
so large meshes require additional RAM. This version keeps results in the
session and leaves saved files on disk. It does not maintain a history database.

## Test

From this directory, run the fixture and view tests with `cargo test --locked`.
The optional installation test uses a standard MOSAIC 0.7.5 installation.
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
.testing/bin/python tests/model_flow.py target/release/mosaic-tui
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
