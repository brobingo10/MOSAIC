# Install MOSAIC

Use **Python 3.12** for the tested model environments. The NumPy solver
also supports Python 3.11 and later. Some pinned model dependencies lack
wheels for newer Python versions. The commands below use a POSIX shell.
Run them from a checkout or unpacked source archive with `pyproject.toml`.
On Windows use `py -3.12 -m venv .venv` and activate the environment with
`.venv\Scripts\Activate.ps1` in PowerShell. Native wheels vary by platform.

## Saved force constants

Follow the [five-minute quickstart](README.md#five-minute-quickstart).
Download the [v0.7.0 wheel](https://github.com/brobingo10/MOSAIC/releases/download/v0.7.0/mosaic_ifc-0.7.0-py3-none-any.whl)
and run these commands from its directory in a fresh environment. The
wheel includes the CLI, library, CUDA sources and one IFC table. The
source archive also includes the tutorials, tests and reference data.

```bash
python -m pip install ./mosaic_ifc-0.7.0-py3-none-any.whl
mosaic example demo.npz
mosaic phonons demo.npz --q 0 .375 .3125
```

If the shell cannot find `mosaic`, check that your environment is active.
`python -m mosaic --version` runs the same command with that interpreter.

## Silicon tutorial

Start in a **new shell** from the source root. This setup was tested on
Linux x86-64. It installs CPU PyTorch first to avoid pulling in CUDA
libraries. The model extra supplies ASE and the native dependencies.
JupyterLab and plotting are optional for ordinary IFC builds.

```bash
python3.12 -m venv .venv-si
. .venv-si/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install '.[chgnet,plots]' jupyterlab
python -m pip check
mosaic backends
```

Expect `No broken requirements found.` and `chgnet 0.4.2` in the package
list. Missing entries for other families are normal. The CHGNet package
includes the trained 0.3.0 checkpoint. The example checks its exact
catalog digest before loading. No manual weight download is needed.

Run the short [silicon script](examples/silicon.py) in this environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/silicon.py
mosaic inspect si.ifc.npz --summary
mosaic phonons si.ifc.npz --q .5 0 .5
```

The two-atom cell gives six X-point frequencies, approximately
8.2052, 8.2052, 10.7838, 10.7838, 12.4052 and 12.4052 THz. The script writes
a new `si.ifc.npz`. Move it before repeating the script.

Open the [notebook](examples/silicon.ipynb) in the same environment.

```bash
jupyter lab examples/silicon.ipynb
```

Choose the environment's Python kernel and **Restart Kernel and Run All Cells**.
The notebook starts from the trained model and creates its own output folder.
For a headless run, use the following command from the source root. Use a
new output name on reruns because nbconvert can replace an existing file.

```bash
jupyter nbconvert --to notebook --execute examples/silicon.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=180
```

Look in `examples/` for `executed.ipynb` and a new `silicon-*` folder
containing the structure, IFC archive, two CSV files, a PNG and a JSON
run record. The example uses fixed geometry. The mesh is illustrative.

## Choose a backend

In a base installation, run `mosaic identify FILE` to inspect a local model
without executing it, and `mosaic backends` to see available family names,
extras, installed package versions and selection flags. Package presence
alone cannot verify a model. Use **one environment per native family**.
NumPy, ASE and e3nn pins differ between extras.

| Model or program | Extra to install | Backend | Selection if needed |
| --- | --- | --- | --- |
| MACE and ScaleShiftMACE | `mace` | `mace` | `--head` |
| NequIP | `nequip` | `nequip` | `--model-key`, `--species-map` |
| Allegro | `allegro` | `nequip` | As for NequIP |
| SevenNet | `sevennet` | `sevennet` | `--modal` |
| CHGNet | `chgnet` | `chgnet` | Choose the fitted file |
| MatterSim M3Gnet | `mattersim` | `mattersim` | Choose the fitted file |
| PyG SchNet | `schnet` | `schnet` | Additive periodic model |
| Prophet | `prophet` | `prophet` | Unfused local model |
| Five-layer O(3) TACE | `tace` | `tace` | Catalogued file or trusted SHA-256, [layout limits](ACCELERATION.md#qualified-scope) |
| TECE | `tace` | `tece` | Single fidelity |
| Portable or custom local programs | `graph` | `graph` | Embedded contract or `--spec` |

For example, set up MACE on Linux x86-64. Replace `mace` in the directory
name and the install command with your extra. For safetensors add
`weights`, as in `'.[mace,weights]'`. TACE and Prophet use pinned source
archives and require access to GitHub. MOSAIC itself never fetches weights.

```bash
python3.12 -m venv .venv-mace
. .venv-mace/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install '.[mace]'
python -m pip check
mosaic backends
```

For CUDA, install the PyTorch build for your hardware **in place of the
CPU install above**, then install the extra. To select a GPU supply
`--device cuda:0` or `device="cuda:0"`. Automatic acceleration operates
on the chosen device. The [qualified CUDA configuration](ACCELERATION.md#qualified-scope)
uses PyTorch 2.10.0 with CUDA 12.8. Other devices can use the ordinary
engine when supported. See [model sources](validation/README.md),
[exact dependency pins](pyproject.toml) and [compatible inputs](COMPATIBILITY.md).

The independent `plots` and `phonopy` extras support plotting and export.
The `local` extra is sufficient for the [teaching chain](examples/chain.py).
Use [the workflow guide](GUIDE.md) for model trust, planning and error recovery.
