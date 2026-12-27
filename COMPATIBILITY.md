# Using MLIP checkpoints with MOSAIC

All backends return the same [image-resolved force constants](FORMAT.md). Start with one small, fully periodic crystal containing elements from your fit. Its geometry should avoid neighbor cutoffs. Check the forces before interpreting frequencies.

## Eligibility is separate from model support

See the [adapter and device matrix](ACCELERATION.md#qualified-scope).
A compatible fine-tune or independent training run can use the same
engines as its parent architecture. MOSAIC first authorizes the input,
then checks the restored operators and the graph. A catalog entry can
authorize a file and supply its display name. The planner uses the same
capability checks for catalogued files and private fits. Explicit engines
and manual batching still take precedence. Keep the exact model digest
and the reconstruction settings with your results.
CUDA source is packaged locally and compiled through the CUDA runtime
compiler only on demand. No weight or compiled kernel is distributed.
Use separate optional environments where native dependencies conflict.

## From a file to a checked IFC table

1. Inspect the file with `mosaic identify FILE`. This works with the base installation.
2. Install the detected family's [extra in a fresh environment](INSTALL.md#choose-a-backend). For example, use `python -m pip install '.[mace]'` from the source tree. Native libraries can require incompatible e3nn, ASE and NumPy versions.
3. Load the model with the correct energy selection. Check the reference size with `validate --plan-only`. Save a table with `validate --save` once the native comparison passes. Reuse a loaded model across geometries.

The following example uses a MACE fit produced by [the synthetic training example](validation/README.md#fits-made-from-scratch). The trust flag here is for a file you just created.

```bash
python -m validation.fit_custom mace trial-mace
export MOSAIC_CHECKPOINT=trial-mace/fit.model
mosaic identify "$MOSAIC_CHECKPOINT"
mosaic describe --trust-checkpoint
mosaic plan trial-mace/heldout.extxyz --trust-checkpoint
mosaic validate trial-mace/heldout.extxyz --trust-checkpoint --plan-only
mosaic validate trial-mace/heldout.extxyz --trust-checkpoint --save check.npz
mosaic phonons check.npz --q 0.137 0.23 -0.18
```

For an additional file with an independently trusted digest, the equivalent Python workflow is

```python
from pathlib import Path
from ase.io import read
import mosaic

source = Path("weights/model")
print(mosaic.identify(source))
expected = Path("trusted-digest.txt").read_text().strip()
net = mosaic.load_backend(checkpoint=source, sha256=expected)
atoms = read("crystal.extxyz")
print(net.describe())
print(mosaic.plan(atoms, net))
print(mosaic.validate(atoms, net, plan_only=True))
fc = mosaic.calculate(atoms, net)
report = mosaic.validate(fc, net, save="checked.ifc.npz")
print(fc.metadata["engine"], report["max_abs"])
```

For `plan`, `calculate` and `validate` the structure can also be a single-frame ASE-readable filename. `validate` also accepts a saved IFC path ending in `.npz`.

Use `device="cuda"` or `--device cuda` with a compatible PyTorch installation. CPU is the default. One-shot calls include `mosaic.calculate(atoms, checkpoint=source, sha256=expected)`, `mosaic.validate(atoms, model=module)` and `mosaic.plan(atoms, net)`. A live model is a native PyTorch module with fitted weights. MOSAIC copies it before freezing and promoting it. Pass a path, a mapping or a native module to `identify` or `load_backend`. These inputs also work as the second argument of `plan`, `calculate` and `validate`. A loaded backend can be reused across structures.

**File selection.** An explicit file wins. Automatic loading then checks `MOSAIC_CHECKPOINT`, then a unique file among the family variables such as `MACE_CHECKPOINT` and `CHGNET_CHECKPOINT`. Naming a backend explicitly selects its family variable. With no file, model or competing environment setting, `plan` retains the weight-free TACE estimate. `--backend auto` requests detection explicitly.

**Trust.** Loading a pickle, native package or saved program can run code. The [catalog](mosaic/checkpoints.py) pins specific files. For other files supply a SHA-256 from an independently trusted source or explicitly accept the file with `trust_checkpoint=True` or `--trust-checkpoint`. A supplied digest must match even with that flag. A digest computed on an unknown download by `identify` alone establishes no trust. The same file policy applies to safetensors because reconstruction also selects native constructors. Trust configuration files, templates and Python dependencies separately. For **TACE files**, use the catalogued original or an independently trusted `sha256=` or `--sha256`. The trust override is disabled for TACE. PyTorch TACE files must load with `weights_only=True`. The constructor accepts the native e3nn TACE model and TensorModel wrapper. Serialized full TACE Python modules are unsupported. A trusted live module or an in-memory tensor mapping with its architecture can also be used.

**What detection does.** The probe hashes the whole file. It inspects container members, metadata and pickle opcode arguments without loading a tensor, executing the pickle, importing a trained model or consulting the filename suffix. Header inspection is limited to 4 MiB per metadata read. The result includes `format`, `backend`, `candidates`, `known_model`, `sha256` and `requires_trust`. For a live module use `identify(model=module)`. A candidate is a routing hint. Multiple matches require an explicit family. A trusted full Python module may declare its graph contract on the class, which is discoverable only when loading it. Loading uses a private copy of the input, verifies its digest before deserialization and validates the actual architecture. Allow temporary storage for a file copy.

## Native compatibility

All energies must be deterministic, twice differentiable local sums at the geometry of interest, in eV with lengths in Å. A fixed neighbor graph, species assignment and energy selection are part of that definition. The following versions are the tested environments. Full dependency details are in [pyproject.toml](pyproject.toml).

| Family and extra | Input and supported energy | Selection and limits |
|---|---|---|
| MACE · `mace` | mace-torch 0.3.17, e3nn 0.4.4. Native `MACE` and `ScaleShiftMACE`, full Python models, reconstructible state plus config, native TorchScript with usable `config.json` | `head` or `--head` for multiple readouts. Native real agnostic interactions including density, residual, attention and nonlinear residual variants. Extra embeddings and fused implementations are excluded. |
| NequIP · `nequip` | NequIP 0.19.2, e3nn 0.6.0. Eager package, reconstructible Lightning checkpoint, live `GraphModel` or `ModuleDict`, unfrozen native TorchScript with named layers, resolved constructor plus tensors | `model_key` or `--model-key` for multiple models. Ordered pair cutoffs, local equivariant convolutions, optional type scale, shift and ZBL. |
| Allegro · `allegro` | nequip-allegro 0.8.3 through the NequIP loader. Checked on generated models with Bessel edge embedding, local tensor products and atomic reduction | The backend is `nequip`. The supported edge mixing stays at one center, so its spatial depth is one even with multiple tensor-product layers. |
| SevenNet · `sevennet` | sevenn 0.13.0. Native E(3) training checkpoints, reconstruction from full training config and state, live e3nn `AtomGraphSequential` | `modal` or `--modal` selects one modality. Compatible accelerator layouts use the native conversion with fitted-parameter checks. Use training weights for frozen deployment files. |
| CHGNet · `chgnet` | chgnet 0.4.2. Native model, `model_args` plus `state_dict`, including nested training files. Checked 0.2.0, 0.3.0 and r2scan | Additive `mlp_first` readout with optional fitted linear AtomRef. Converts intensive outputs to a total. Both bond directions and ordered angle pairs are required. |
| MatterSim · `mattersim` | mattersim 1.1.2, ASE 3.26.0. Native `M3Gnet`, `model_args` plus `model` state. Checked v1.0.0-5M and a generated smaller model | Uses the stored model parameters and elemental scaling. No optimizer or EMA substitution. Directed three-body blocks with the supported spherical basis. Use a separate environment for this ASE pin. |
| SchNet · `schnet` | PyTorch Geometric 2.8.1 `SchNet` with additive energy readout. Native model or weights and constructor. Checked on generated networks | Extends its radius graph periodically. Rejects structures exceeding the trained neighbor cap, dipole heads, mean pooling and custom graph constructors. A molecular fit needs physical justification for periodic use. |
| Prophet · `prophet` | prophet-mlip 0.1.0 and e3nn 0.6.0. JSON header followed by PyTorch state, complete constructor plus tensors, or a live module with sorted `atomic_numbers`. Checked Prophet-OAME-MBD | Supports the unfused local blocks with ordinary weights. Counts the initial radial aggregation as a neighbor hop. No indexed weights or denoising. |
| TECE · `tace` | Local `TensorModel` with SO(2) attention from the pinned TACE package. Live model or state with full training configuration. Checked TECE-OAM-RRA-1.0 | Backend `tece`. Single fidelity, final energy head, fixed element attributes and supported unfused interactions. |
| TACE · `tace` | Native uncapped five-layer O(3) TensorModel, including TACE-OAM-L and compatible fits | Backend `tace`. Validation and portable export require the native convention. |
| Local PyTorch · `graph` | Live or saved Python module with a graph declaration, MOSAIC TorchScript, or a dynamic torch.export graph | See [the contract below](#local-pytorch-models). The graph extra is also the runtime for converted models. |

The NequIP symbol mapping defaults to matching element names. For non-element type labels, automatic loading can read a complete unambiguous `ChemicalSpeciesToAtomTypeMapper` in a single-model package or Lightning training configuration. Otherwise pass e.g. `species_map={"C": "carbonSite", "Si": "siliconSite"}` or `--species-map '{"C":"carbonSite","Si":"siliconSite"}'`. Explicit selections take precedence. Keep the selected head, modality and type mapping with the result. A training configuration can still depend on its original packages or base model.

## Restoring state dictionaries

The loader accepts bare tensors keyed by name or a single `state_dict`, `model_state_dict`, `weights` or `model` payload on disk or in memory. A training dictionary can wrap a second such mapping under `model`. Competing weight sources are ambiguous. Optimizer state is ignored. It recognizes standard PyTorch parallel and compiled wrappers. Common leading `module.`, `_orig_mod.`, `model.` and `net.` namespaces can be removed as a whole. Reconstruction checks the full tensor set, shapes, numeric kinds, finite values and the reloaded state, including tied parameters. It promotes before transfer to retain stored FP64 values. Format-specific migrations are recorded in `describe()`.

Tensor names can identify a family while leaving the cutoff, normalization, type order or even the model's nonlinearities unknown. Supply the actual training configuration or a matching template. Shape compatibility cannot verify non-tensor settings.

```python
net = mosaic.load_backend(checkpoint="weights.pth", sha256=expected, template=original_module)
net = mosaic.load_backend("schnet", "weights.pth", sha256=expected, config="constructor.json")
net = mosaic.load_backend(checkpoint=original_module.state_dict(), template=original_module)
```

```bash
mosaic describe --checkpoint weights.pth --sha256 "$WEIGHTS_SHA" \
  --template original.model --template-sha256 "$TEMPLATE_SHA"
mosaic describe --backend schnet --checkpoint weights.pth --sha256 "$WEIGHTS_SHA" \
  --config constructor.json
```

The CLI template is itself a loadable native file with a separate trust check. Python accepts the original native module. An in-memory state dictionary is copied and hashed directly. Pass the raw mapping to `checkpoint=` and use `model=` for complete modules. File authorization flags only apply to files.

Choose one architecture source. For constructor-based reconstruction, use the native configuration expected by that family. Typical embedded keys are `config`, `model_config` and `model_args`. The separate `config` option takes a JSON object or path. Use resolved NequIP model constructor options with an allowed `_target_`, training configuration for SevenNet, and constructor arguments for SchNet, CHGNet and MatterSim. MACE accepts its supported exported constructor dialect. TECE expects the full training model parameters including `cfg` and statistics. For Prophet keep the complete constructor header, sorted elements and corresponding atomic reference energies. Its native archives omit the parameter-free angular tensor products. Only their constructor buffers can be regenerated. A model stripped of necessary buffers, layer names, or basis conventions may require the original training environment.

For safetensors install the `weights` extra alongside the family extra. You can embed JSON in the string metadata entry `mosaic` with schema `{"format":"mosaic.weights/1","backend":"schnet","config":{...}}`. Supply a complete constructor in place of the ellipsis. Preserve every registered name, including tensors sharing storage. [The tests](tests/test_families.py) show how to clone aliased values for serialization.

### Directories and sharded weights

Pass a local directory with exactly one of `model.safetensors`, `pytorch_model.bin`, `model.safetensors.index.json` or `pytorch_model.bin.index.json`. An explicit JSON index with a `weight_map` can also be passed directly, independent of its name. The map assigns every tensor name to a file in the same directory. MOSAIC checks each shard against the index and requires one serialization format across all the shards. Use regular files with simple filenames. Symlinks, subdirectories in the map, duplicate JSON keys and references to the metadata itself are rejected.

Each member contains a flat tensor dictionary. PyTorch members load with `weights_only=True`. An optional `config.json` contains constructor parameters or the `mosaic.weights/1` wrapper above. Configurations embedded in multiple members must agree. With no constructor metadata, supply the original architecture separately.

```bash
mosaic identify ./model_directory
mosaic describe --checkpoint ./model_directory --sha256 "$TRUSTED_BUNDLE_SHA"
```

For `sha256_kind="bundle"`, `members` maps each filename to its lowercase SHA-256, including any index and `config.json`. To compute the bundle digest from trusted file digests in Python, use the following recipe.

```python
import hashlib
import json

raw = json.dumps(members, sort_keys=True, separators=(",", ":")).encode()
bundle_sha256 = hashlib.sha256(b"mosaic.bundle/1\0" + raw).hexdigest()
```

Changing a member name, weight byte or configuration changes this digest. A single-file path authenticates only that file. Allow space for a private snapshot of all selected files and enough RAM to assemble the fitted state.

## Convert once and reuse

The loader restores training artifacts in memory automatically. Optional export creates a separate runnable model for a common environment. Export on CPU in the matching native environment. Choose the intended energy head or modality at this step.

```bash
mosaic convert-model portable.pt --checkpoint trial-mace/fit.model \
  --trust-checkpoint --check trial-mace/heldout.extxyz
```

The command prints the new digest, embedded specification and measured discrepancies. Keep that digest with the artifact. In a separate environment with `python -m pip install '.[graph]'`, set `PORTABLE_SHA` to the digest returned by your trusted conversion and run

```bash
mosaic identify portable.pt
mosaic validate trial-mace/heldout.extxyz --checkpoint portable.pt --sha256 "$PORTABLE_SHA"
mosaic build trial-mace/heldout.extxyz result.npz --checkpoint portable.pt --sha256 "$PORTABLE_SHA"
```

```python
report = mosaic.convert_model(net, "net.pt", check=atoms)
portable = mosaic.load_backend("net.pt", sha256=report["sha256"])
print(portable.describe()["origin"])
fc = mosaic.calculate(atoms, portable)
```

The exporter loads the serialized bytes again and compares outputs, bond gradients and mixed Hessian-vector products on two graph sizes. With `check` it also checks the complete image table against the native builder, whose result must agree with the native periodic total energy. It refuses to overwrite an existing file. `mosaic convert` keeps its historical meaning of importing legacy IFC data.

The saved TorchScript program includes a `mosaic.json` graph specification, weights, species lookup, selected energy branch and the original digest. Its own digest identifies the converted bytes. A converted model needs PyTorch, ASE, matscipy and NumPy for IFC generation. Native MLIP packages and e3nn are unnecessary for the qualified exports. Serialization is version dependent. The qualified runtime uses PyTorch 2.10.0. Unsupported operators can still prevent export. Use native loading in that case. A portable-only validation checks the portable forward. Keep the native comparison for evidence of faithful conversion.

For TACE, TECE and Prophet the converter traces the tensor operations of recognized layers inside a scripted receiver program. These models have fixed architectural branches. The converter replaces traced CPU allocation devices with the input device, using PyTorch 2.10.0 graph internals. File sizes can exceed 1 GiB for promoted models. Allow space for the original, a private input copy, the output and the copy used by `--check`. Use `--check` with representative structures. Two conversion probes cannot establish equivalence for new data-dependent branches.

## Local PyTorch models

Use [the two-hop example](examples/graph_energy.py) for a new architecture. The forward method accepts three inputs.

| Argument | Shape and dtype | Meaning |
|---|---|---|
| `numbers` | `[N]` int64 | True atomic numbers, including repeated images |
| `edge_index` | `[2,E]` int64 | First row centers, second row neighbors |
| `vectors` | `[E,3]` float64 | Center-to-neighbor vectors in Å, including cell shifts |

Return one scalar eV contribution per site in shape `[N]` or `[N,1]`. Declare the input units, species, cutoff and an upper bound on the number of spatial neighbor hops. The declaration can be a module attribute `mosaic_spec` or a separate `spec=` dictionary. For an existing compatible program without embedded metadata use `--spec spec.json`.

```json
{
  "format": "mosaic.graph/1",
  "name": "Two-hop example",
  "energy_unit": "eV",
  "length_unit": "angstrom",
  "atomic_numbers": [6, 14],
  "cutoff_A": 2.65,
  "layers": 2
}
```

- Set `energy_output` to `"total"` for a scalar sum or `"mean"` for a scalar average over the local terms. The default is `"site"`. For dictionary outputs use `energy_key` to select the tensor. See `ScalarEnergy` in the example. A global readout with nonlinear dependence on the whole crystal violates this contract.
- Optional `pair_cutoffs` is a list of directed `[center_Z, neighbor_Z, cutoff_A]` entries within the global cutoff. Other pairs inherit the global value. `max_neighbors` rejects a truncated neighborhood.
- Set `requires_neighbors` to `true` if every center needs at least one incoming edge. This applies to exported TACE and TECE receivers.
- Optional `radial_cutoffs_A` lists internal mask radii strictly inside `cutoff_A`. These add cutoff proximity checks. The model still applies its masks in the forward pass.
- Optional `bond_cutoff_A` requires both directions of each bond and adds three int64 inputs. `representatives[B]` selects the first directed edge per undirected periodic bond. `inverse[E]` maps directed edges to bond rows. `angles[2,T]` contains ordered pairs of distinct short edges sharing a center. Bond representatives may reverse when the graph is translated. Use reversal-invariant bond features or track the orientation explicitly.

The model must accept variable site and edge counts, preserve input order and work on disconnected copies. Keep all geometry dependence in the supplied vectors. No inference-time detaching, explicit downcasts, global pooling before the site contributions, stochastic updates or couplings beyond the declared hops. Only the local model author can establish these assumptions for arbitrary Python code. A finite sample cannot prove locality. Check multiple cells and negative controls. A too-small hop count can produce incomplete IFCs.

```python
from examples.graph_energy import SiteEnergy
from mosaic.graph import save_graph
from validation.extended_models import structure
from mosaic import load_backend, validate

model = SiteEnergy()
crystal = structure("sic")
print(validate(crystal, model=model)["max_abs"])
saved = save_graph(model, "example.pt")
backend = load_backend("example.pt", sha256=saved["sha256"])
print(validate(crystal, backend)["max_abs"])
```

`save_graph` uses TorchScript by default. `format="torch-export"` requests a dynamic torch.export program for the three-input interface. Both check the reloaded program on two input sizes. Traced programs with fixed shapes, mutations, device-specific constants and unsupported dynamic operations may fail. Prefer the CPU for export. An inference binary, force-only predictor, ONNX file or arbitrary TorchScript graph lacking the required callable interface cannot supply the missing derivatives automatically.

## Efficient derivatives

Automatic loading chooses a strategy from the validated model and the actual periodic support. Use `plan` to see the choice before differentiating. A numerical failure is surfaced to the caller. Selection is a cost heuristic, so compare strategies on your workload. Named and detected models now both use automatic planning by default. For the previous named MACE, NequIP and SevenNet engine, pass `engine="projected"` or `--engine projected`. See [compatibility settings](ACCELERATION.md#changes-from-rc1-and-v061).

| Engine | Work it shares |
|---|---|
| `graph` | Builds one finite neighborhood of all relevant translated energies. Only the 3N central Cartesian rows are differentiated. Small CUDA graphs can batch rows with disconnected replicas. |
| `projected` | The original projected derivatives on independent image slots, available for receiver models. |
| `grouped` | Combines independent receivers and reuses Cartesian seeds across them. |
| `edge` | For supported affine sender messages, evaluates geometry and mixed derivatives per edge, then projects only the site nonlinearity. |
| `product` | Checks ScaleShiftMACE layer structure, quadratic or cubic symmetric products and readout layout. Handles supported density and gated residual interactions, multiple heads and pair repulsion. The two-stage density specialization reports `omat`. |
| `fields` | Shares primitive feature-space Jacobians and adjoint-contracted curvature across image translations. Used for large supported CHGNet, MatterSim and SchNet neighborhoods and available for declared custom field programs. |
| TACE | Native TACE keeps its dedicated kernel. Exported TACE uses the shared receiver engines. |

`tile` limits chunks of contraction work. `row_batch` counts image sites when Cartesian batching applies. On CUDA set it only with explicit `graph`, `grouped` or `edge`. The product and field paths have their own batching. The planner reports structural counts and padded output bytes. These exclude model storage, saved activations, partial derivatives, workspaces and allocator overhead. A lifted graph or a full feature-space Hessian can still be expensive. See [benchmarks](PERFORMANCE.md) and the [derivation](FORMAT.md).

### Decomposing a new energy

For one-hop networks, [the receiver example](examples/receiver_energy.py) uses `mosaic.graph.receiver_model(embedding, steps, atomic_numbers=..., cutoff_A=...)`. The order of `atomic_numbers` defines type indices. Each step takes `(type_indices, features, edge_index, vectors, count)` and updates the first `count` centers only. Return shape `[count,C]`, ending at `C=1`. Each output row may depend only on that center and its incoming edges. Steps can share weights and use variable widths. The default supports general nonlinear message functions.

Opt in to `affine_messages=True` only for the following algebra. A step's `pre(types, h, edge, r)` must return a local affine self term plus a sum of messages affine in each sender state at fixed geometry, and an optional geometry-only pair sum at the final step. No message may depend on another edge or a variable center state. `finish(types, z, old)` may be nonlinear but must be row-local. The step's full forward must agree with the split. The implementation checks values during the edge calculation. Call `validate` to check derivatives as well.

For faster transport of sender derivatives, an affine step can optionally expose `mosaic_tangent(types, t, edge, r)`, as in `FastStep`. Given FP64 feature directions `t[N,K,C]`, return the two linear actions `local[N,K,D]` and `bond[E,K,D]`. Preserve directed-edge order. Constant offsets, including modality embeddings, have zero tangent. MOSAIC checks shape, precision and a deterministic direction against automatic differentiation on each active layer. Geometry and mixed derivatives still come from the full preactivation. Omitting the hook uses automatic differentiation throughout. Check `fc.metadata["tangent_layers"]` on the edge path.

For a custom whole-graph site-energy model, `mosaic_fields(tape)` can supply an optional primitive program. See `SiteEnergy.mosaic_fields`. `tape.vectors` is the bond vector field. `tape.apply(fn, *rows)` applies an FP64 matrix-valued row function to equally many rows. `tape.centers(field)` and `tape.neighbors(field)` supply the rows in the frame of each center. `tape.aggregate` performs a row function followed by a sum at the center. Return one column per primitive site. Express **every** gather, shift and reduction through the tape. A row function may use constants and fixed attributes, but may never mix rows or capture other geometry-dependent tensors. This Python hook is for live models. A generic saved graph retains its ordinary forward.

## Numerical and operational limits

- Use fixed periodic cells, unwrapped input positions and a nonsingular lattice. The graph builder rejects coincidences, neighbors within 10⁻⁸ Å of a cutoff, a minimum cell singular value below 0.5 Å and excessive integer support grids. CHGNet and MatterSim require a neighbor for every atom.
- The FP64 calculation retains the values stored in training, including any prior rounding. Validation checks energy, forces and ordered image blocks against a full energy forward. It cannot certify the physical quality of a fit. Run `validate --plan-only` before large references.
- Keep loaded backends immutable. Version counters detect ordinary edits in optimized paths but cannot protect against arbitrary hooks, `.data` edits or changes to non-tensor attributes. For a live model, `sha256_kind="state_dict"` identifies named tensors. Keep the non-tensor settings and code too.
- Use a single thread of control per Python process for loading, conversion and construction. The native libraries use process-global settings including PyTorch's default dtype. Conversion temporarily restores dense PyTorch selection functions in environments with PyG HashTensor wrappers. Independent processes can use different environments.
- Long-range electrostatics, charge equilibration, global attention, additional variable charge or spin inputs and nondifferentiable inference kernels generally require separate implementations. Never approximate missing contributions by silently dropping them.
