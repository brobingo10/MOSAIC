# Everyday MOSAIC workflows

Start with the [five-minute example](README.md#five-minute-quickstart)
or the [Jupyter tutorial](examples/silicon.ipynb). Run `mosaic --help` to
see all commands. Use `mosaic phonons --help` for path and mesh examples.

## Use your own model

Use a small, fully periodic crystal with a three-dimensional cell and
elements covered by the fit. Keep coordinates in Å. MOSAIC expects a
smooth, finite-range energy in eV. A checkpoint can execute code.
Get the expected SHA-256 digest from a trusted provider independently
of the model download. `identify` alone cannot establish trust.

Export `MODEL` as the local file path and `TRUSTED_SHA256` as that digest.
Use the base environment for discovery.

```bash
mosaic identify "$MODEL"
mosaic backends
```

[Install the corresponding extra](INSTALL.md#choose-a-backend). In that
environment, replace `cell.extxyz` with your single ASE-readable structure.
For a multi-head or multi-fidelity model, supply the same selection flags
to every model command. Catalogued checkpoints can omit `--sha256`.

```bash
mosaic describe --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256"
mosaic plan cell.extxyz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
mosaic build cell.extxyz new.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
mosaic inspect new.npz --summary
mosaic phonons new.npz --q 0 0 0
```

The plan estimates the padded output, excluding the model and working
memory. Read the device, engine and acceleration line before building.
Eligibility is checked again at build time. The archive records the actual
choice. Omit `--summary` for JSON. Progress and native library messages
go to standard error. Use a new output filename for every build.

For a new fit, separately check the derivatives against the native energy.
Inspect the reference size first, since this can cost much more than a
build. To check the saved coefficients use the archive as input.

```bash
mosaic validate new.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --plan-only --summary
mosaic validate new.npz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" --summary
```

To save only after a passed comparison, use the structure as input to
`validate` with `--save checked.npz` in place of `build`. Validation checks
the implementation against the specified model. Assess physical accuracy
and stability separately.

## Reuse a loaded model in Python

Use a structure filename, ASE `Atoms` or `mosaic.Crystal` with `plan`,
`calculate` and `validate`. Only `validate` also accepts an IFC object or
a saved IFC `.npz` path. Keep the loaded model immutable and run builds
serially within a process.

```python
import os
import mosaic

model = mosaic.load_backend(checkpoint=os.environ["MODEL"], sha256=os.environ["TRUSTED_SHA256"])
forecast = mosaic.plan("cell.extxyz", model)
print(mosaic.execution_summary(forecast))
fc = mosaic.calculate("cell.extxyz", model)
print(mosaic.execution_summary(fc))
print(fc.diagnostics())
fc.save("python.ifc.npz")
```

The family is optional. `load_backend("mace", checkpoint=file)` and
`load_backend(backend="mace", checkpoint=file)` select the same loader.
For one calculation, pass the same loading options to
`calculate("cell.extxyz", checkpoint=file, sha256=digest)`. Reusing a loaded
backend avoids repeated restoration. Set options such as `device`, `head`
and `engine` when loading it.

## Query any saved table

This example starts from `demo.npz` in the quickstart. The frequencies
are signed THz, including all three acoustic modes. A negative frequency
denotes an imaginary mode. Eigenvectors are mass weighted and stored as
columns. `mesh_frequencies` uses the same point order as `mesh`.

```python
from mosaic import IFCs, mesh, path

fc = IFCs.load("demo.npz")
q = [0, 0.375, 0.3125]
nu, modes = fc.modes(q)
waves = path([[0, 0, 0], q], intervals=40)
bands = fc.frequencies(waves)
grid = fc.mesh_frequencies((8, 8, 8))
print(bands.shape, grid.shape, mesh((8, 8, 8)).shape)
```

The shapes are `(41, 12)`, `(512, 12)` and `(512, 3)`.
`fc.hessian(q)` returns eV/Å² and `fc.dynamical_matrix(q)` returns THz².
The solver preserves the input basis and masses. Check the maximum force,
acoustic sum-rule residual and reciprocity before interpreting soft modes.
No sum-rule repair is applied.

## If something goes wrong

| Symptom | Next step |
| --- | --- |
| Python cannot import the model package | Activate its environment, compare `python -m pip check` with `mosaic backends`, then use the [matching extra](INSTALL.md#choose-a-backend). |
| Checkpoint rejected | Verify the file, digest and chosen family. Use `--trust-checkpoint` only for a file you independently trust. A supplied digest must match. For a private TACE fit use `--sha256` and a trusted training record. |
| Multiple checkpoint variables | Supply `--checkpoint PATH`. Naming a family selects its own variable, such as `MACE_CHECKPOINT`. |
| Unknown architecture or bare tensors | Supply the original constructor or template. See [checkpoint formats](COMPATIBILITY.md). |
| Plan says weight-free TACE | Provide the model file explicitly. This historical estimate checks only structural support. |
| No acceleration or a different engine | Read `--summary`. Remove a fixed engine or row batch to restore automatic planning. Check the [qualified model and device list](ACCELERATION.md#qualified-scope). |
| MACE mentions missing cuEquivariance | That warning concerns an optional native library. Check the MOSAIC engine in `--summary`. For example, `omat` with a fallback to the native polynomial kernel still uses specialized MACE derivatives. |
| CUDA unavailable | Use `--device cpu` and remove CUDA-only options, or check the visible device and PyTorch build. |
| Cell or neighbor error | Check the units, periodic flags, duplicate sites and cutoff distances. A neighbor at a cutoff makes the fixed-graph Hessian ambiguous. |
| Output already exists | Choose a new path. Existing IFCs and CLI CSV files are protected against replacement. |

For advanced use see [live modules and conversion](COMPATIBILITY.md),
[GPU budgets and incremental edits](ACCELERATION.md), the [file format](FORMAT.md)
and the [numerical controls](validation/README.md).
