# MOSAIC 0.1 · Image-resolved harmonic force constants

MOSAIC builds a reusable table of second-order interatomic force constants (IFCs) for a periodic crystal. Each block retains its **relative lattice translation**. You can evaluate frequencies and complex eigenvectors at a new wave vector without rerunning the potential or choosing a force supercell.

The first trained-model adapter supports **one pinned TACE-OAM-L checkpoint**. A small PyTorch implementation demonstrates how another local message-passing model can use the same derivative construction. The public interface and file format are experimental. A speed advantage over other methods is an open research question.

[IFC format and adapter contract](FORMAT.md) · [Validation and limitations](validation/README.md) · [Example data](examples/la.ifc.npz) · [Dispersion CSV](examples/la-path.csv)

![Twelve branches and a close view of the soft mode in the La2IrPt example](examples/la-path.png)

## Quick start

Use Python 3.11 or later. Run these commands in a fresh environment from the repository root. The included La₂IrPt example contains the force constants, so you can calculate phonons without a model checkpoint.

```bash
python -m pip install .
mosaic inspect examples/la.ifc.npz
mosaic phonons examples/la.ifc.npz --q 0 .375 .3125
mosaic phonons examples/la.ifc.npz --mesh 8 8 8 -o mesh.csv
```

At fractional wave vector (0, 0.375, 0.3125), the lowest of the 12 branches is **−0.1033416363 THz**. Negative values denote imaginary frequencies. The plot connects sorted eigenvalues and does not track mode polarization through a crossing.

## Optional dependencies

Only NumPy is required to load the archive, calculate phonons and exchange blocks. Install optional dependencies for the capabilities you need.

| Feature | Installation |
|---|---|
| Small differentiable PyTorch models | `python -m pip install '.[local]'` |
| Phonopy bridge | `python -m pip install '.[phonopy]'` |
| TACE adapter, including ASE and matscipy | `python -m pip install '.[tace]'` |

The TACE extra pins the upstream TACE source revision. Supply a local `TACE-OAM-L.pt` through `--checkpoint` or `TACE_CHECKPOINT`. MOSAIC checks the digest before loading. No weights are bundled or downloaded by the calculator.

## Build IFCs from a crystal

To reconstruct the IFCs from the structure and then compute a path, use a fresh output filename for each run.

```bash
mosaic plan examples/la.extxyz
mosaic build examples/la.extxyz la-new.npz --tile 8
mosaic phonons la-new.npz \
  --q 0 0 0 --q 0 .375 .3125 --q 0 0 .5 --intervals 40 -o path.csv
```

## Use from Python

```python
from mosaic import IFCs, path

fc = IFCs.load("examples/la.ifc.npz")
q = [0.0, 0.375, 0.3125]
print(fc.diagnostics())
H = fc.hessian(q)                          # eV/Å²
D = fc.dynamical_matrix(q)                 # THz²
nu, modes = fc.modes(q, gauge="position")  # THz, eigenvectors in columns
bands = fc.frequencies(path([[0, 0, 0], q], 40))
grid = fc.mesh_frequencies((8, 8, 8))
for i, j, R, block in fc.iter_blocks():
    print(i, j, R, block)
    break
```

The public construction interface is `calculate(atoms, backend)`. It accepts `ase.Atoms` or a `mosaic.Crystal`. It preserves unwrapped positions, ordering, lattice and masses. You can reuse the model for multiple structures.

```python
import os
from ase.io import read
from mosaic import calculate
from mosaic.tace import TACE

backend = TACE(os.environ["TACE_CHECKPOINT"])  # CPU by default
fc = calculate(read("examples/la.extxyz"), backend)
fc.save("new.ifc.npz")
```

For local functions, see [the small two-layer example](examples/chain.py). The `LocalModel` adapter computes the local Jacobians and adjoint-weighted Hessians with PyTorch autograd. Its dense intermediate matrices make it a reference implementation for small models. An arbitrary ASE force calculator lacks the required local differentiation interface.

### Phonopy interoperability

```python
from mosaic.phonopy import fold_to_phonopy

ph = fold_to_phonopy(fc, (2, 1, 4))
commensurate = ph.run_qpoints([[0.5, 0, 0.25]])
```

This optional operation sums force constants into a finite diagonal supercell in Phonopy's atom order. Only waves with integral componentwise products `q * repeats` have guaranteed matching phases after folding. Keep the original archive for arbitrary waves. Comparing complex matrices requires the same basis order, position gauge, masses and frequency conversion.

## Interpretation and cost

* Supply a single fully periodic, preferably relaxed structure. The Hessian is unconstrained at fixed cell. ASE constraints, magnetic state, charges and calculator settings are outside this input contract. Inspect the maximum force before interpreting a soft mode.
* Exact here means all derivative paths of a smooth, finite-range **fixed graph**, subject to floating-point error. It says nothing about the agreement of the MLIP with experiment or DFT. Explicit long-range electrostatics and nonanalytic corrections are outside this release.
* `plan` estimates support before loading the model. `coord_pairs` counts ordered coordinate pairs over receivers and layers. `output_bytes` covers the padded accumulator. `fp64_hidden_peak` omits skip buffers, derivative caches, other temporaries and allocator overhead. None is a guaranteed memory bound or wall time.
* Use `--q` repeatedly, `--file` with whitespace-separated triples, or `--mesh NX NY NZ`. Point lists use batched direct Fourier sums. Meshes use FFTs one plane at a time. `--batch` limits the eigensolver batch and direct Fourier batch. The archive still stores dense atom-pair arrays per translation.
* All 3n branches are returned, including the three Γ translations. No acoustic projection, relaxation or symmetry correction is applied. Near zero, rounding can change a signed square root visibly. A finite mesh cannot prove global stability.

## Development priorities

1. Require a second **trained** architecture to pass the same image and phase checks without changing the solver or file format.
2. Compare the IFC build against streamed extended-graph differentiation using the same downstream routines. Measure memory, accuracy and failures alongside time.
3. Measure end-to-end crossovers against direct Bloch response and converged Phonopy. Optimize the measured bottleneck before enlarging the scope.

See the [validation record](validation/README.md) for the checks completed so far.
