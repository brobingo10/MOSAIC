# IFCs from an existing ASE calculator

Use this entry point when a trusted ASE calculator already holds the potential
you want to differentiate. Install the matching MOSAIC extra in that Python
environment, for example `python -m pip install 'mosaic-ifc[mace]'` for MACE.
Keep the model families in separate environments when their NumPy, matscipy
or e3nn pins differ.

```python
import mosaic

# atoms is an ase.Atoms with a supported calculator attached.
fc = mosaic.from_ase(atoms)
fc.save("fc.npz")
print(mosaic.execution_summary(fc))
print(fc.frequencies([0.173, -0.397, 0.263]))  # signed THz
```

For an unattached calculator use `mosaic.from_ase(atoms, calculator=calc)`.
An explicit non-None calculator wins even if a different one is attached.
The bridge leaves the attachment in place and calls neither calculator.
Omitting it or passing `None` uses `atoms.calc`. The separate
`mosaic.Crystal.from_ase(atoms)` converts geometry only.

For example, to check that a multi-head MACE calculator is using the head
you expect, pass its exact name. Substitute the name from your model.

```python
fc = mosaic.from_ase(atoms, calculator=mace_calc, head="PBE")
print(fc.metadata["head"], fc.metadata["ase_calculator"]["floating_dtypes"])
```

Use a fully periodic cell with independent lattice vectors. The calculation
uses the input atom order, Cartesian positions, cell and masses. It gives
the **unconstrained** energy Hessian in eV/Å² and forces in eV/Å. ASE
constraints, including restraints that add energy, stay on the original
atoms and are excluded. Compare against ASE with `apply_constraint=False`.
No relaxation or acoustic projection is applied. Each block `(i, j, R)`
couples atom `i` to atom `j` translated by the signed lattice vector `R`.
The default Fourier phase is exp(+2πi q·R) with fractional reciprocal q.
MOSAIC rejects neighbors at a cutoff where the fixed graph is ambiguous.

## Reuse one private copy

```python
from mosaic.ase_bridge import backend_from_calculator

backend = backend_from_calculator(atoms.calc, device="cpu")
plan = mosaic.plan(atoms, backend)
print(mosaic.execution_summary(plan))
fc = mosaic.calculate(atoms, backend)
other_fc = mosaic.calculate(other_atoms, backend)
```

The default target is **CPU**, independent of the calculator's device.
`device="cuda:0"` requests a visible GPU through the normal MOSAIC loader.
The source model stays in place. Allow memory for a private copy, including
temporary storage on the original device during copying. The backend freezes
the copy for evaluation and promotes floating tensors to FP64. This can
change the last digits of FP32 energies and forces. Keep the backend fixed
and convert again after changing weights, heads, modalities or type maps.

Pass execution options to `from_ase` or `backend_from_calculator` at conversion
time. The usual named `load_backend` rules apply to `engine`, `acceleration`,
`tile`, `row_batch`, `workspace_bytes`, `host_table_limit` and MACE's
`mace_fast`. Automatic selection is the default. For MACE, NequIP and
SevenNet, omitting `engine` with `acceleration="off"` or a specified
`row_batch` retains the named loader's projected default. Set
`engine="auto"` explicitly for ordinary automatic selection with acceleration
off. Inspect the actual engine and fallback reason with
`mosaic.execution_summary(fc)`.

Selections come from the live calculator. You can repeat `head=`, `modal=`
or `species_map=` for the applicable family as a consistency check.
A conflicting value raises an error. The NequIP calculator contains one
already selected model, so no `model_key=` is accepted. The native loader's
`sole_model` key describes that module in memory. The original file key
may be unavailable.

## Support and tested configurations

The CPU checks used Python 3.12.16, ASE 3.29.0 and PyTorch 2.10.0+cu128.
The [CHGNet example](../examples/ase_existing_calculator.py) runs from
the source tree after running `python -m pip install 'mosaic-ifc[chgnet]'` in
a fresh environment. Run `python examples/ase_existing_calculator.py` in
a directory where `ase-si.ifc.npz` does not exist.

| Extra and package | Accepted calculator | CPU cases checked |
| --- | --- | --- |
| `mace` · mace-torch 0.3.17, e3nn 0.4.4 | `mace.calculators.MACECalculator`, one native local MACE or ScaleShiftMACE with one selected head | ScaleShiftMACE with the second of two heads in FP32 and FP64, MACE-OMAT-0 medium in FP64 |
| `nequip` · nequip 0.19.2, e3nn 0.6.0 | `nequip.integrations.ase.NequIPCalculator`, eager NequIP GNN with a species mapper then an ASE or matscipy neighbor list | Custom type names and directed pair cutoffs in FP64, eager NequIP-OAM-S with a subset map and mixed FP32/FP64 tensors |
| `sevennet` · sevenn 0.13.0, e3nn 0.6.0 | `sevenn.calculator.SevenNetCalculator`, native local E(3) model with its matching type map and modality | SevenNet-MF-0 with PBE selected and a single-fidelity model instance, both FP32 |
| `chgnet` · chgnet 0.4.2 | `chgnet.model.dynamics.CHGNetCalculator`, native additive readout with optional fitted AtomRef | Bundled 0.3.0, intensive energy converted to total eV, FP32 |

The bridge accepts only native eV and Å and exact calculator classes.
It rejects committees, sums such as D3 corrections, custom calculator
subclasses, forward hooks, external fields, unsupported transforms, and
compiled or fused deployments. Internal e3nn code generation is supported.
Allegro calculators are outside this bridge. Plain MACE, other checkpoint
variants, other package versions and GPU execution were not verified here.
CHGNet's `on_isolated_atoms="error"` also rejects empty neighborhoods in
MOSAIC. For physically meaningful results use connected periodic structures.

Use the original eager trained model or an authorized training checkpoint
with `mosaic.load_backend` if only an opaque deployment is attached.
For an added correction the native energy must represent the complete
potential. MOSAIC cannot recover missing terms from a force callback.
There is no finite-difference fallback.

## Inspect a calculator in Python

```python
from mosaic.ase_bridge import inspect_calculator

report = inspect_calculator(atoms.calc)
print(report["family"], report["options"])
if report["supported"]:
    print(report["calculator"]["selection"])
    print(report["architecture"]["atomic_numbers"])
else:
    print(report["reason"])
```

The report is plain data. `family` is `None` for an unknown calculator.
Inspection checks the same conversion on a temporary CPU backend without
requesting ASE forces. It incurs the copy and hashing cost. If you plan to
build immediately, convert once and use `backend.describe()` instead.
Only a structure-specific plan can check the graph and engine. Use trusted,
unmodified native objects in a single Python session. Avoid concurrent
mutation of the model or process-wide PyTorch defaults during conversion
and differentiation.

`fc.metadata["ase_calculator"]` records the calculator class, package
version, source device, floating tensor dtypes, FP64 promotion and selection.
The existing `checkpoint_format="live"` and `sha256_kind="state_dict"`
identify the digest of named tensors before promotion. It excludes settings
such as head selection. Preserve the full metadata. A live tensor digest
cannot authorize a checkpoint file. The bridge reads no paths from the
calculator. Analyze saved IFCs in any standard MOSAIC installation without
the calculator or its model runtime.
