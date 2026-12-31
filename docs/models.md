# Using a local MLIP library

Put your checkpoints in a directory you choose. For a catalogued MACE-OMAT
checkpoint, use a separate Python environment and a fully periodic
ASE-readable structure. Scripts default to CPU with automatic engine
selection. The terminal prefers CUDA when available.

```sh
python -m pip install 'mosaic-ifc[mace]'
export MOSAIC_MODEL_DIR="$HOME/my-potentials"
mosaic models list
mosaic models info mace-omat-0-medium
mosaic plan POSCAR --model mace-omat-0-medium --summary
mosaic build POSCAR fc.npz --model mace-omat-0-medium --summary
mosaic inspect fc.npz --summary
```

Choose a new output path for each build. To prefer CUDA, add
`--device auto` to both plan and build. Use `--device cuda:0` to require
the first visible GPU. These commands never fetch weights.
For more details on a trusted model, use `mosaic describe --model ID`.
To estimate the cost of an independent derivative check, use
`mosaic validate fc.npz --model ID --plan-only --summary`.

## Finding a checkpoint

The first applicable location wins.

1. Pass `--model-dir PATH` after `models list`, `models info ID` or on the
   command that uses `--model ID`.
2. Set `MOSAIC_MODEL_DIR`.
3. Use `$XDG_DATA_HOME/mosaic/models`, normally `~/.local/share/mosaic/models`.

The listing shows the effective directory. It must already exist and may be
read-only. MOSAIC scans regular files recursively, including hidden files.
It reports symlinks and special files without following them inside the library.
Keep unrelated large files elsewhere. Each lookup scans afresh and reads the
contents to compute SHA-256. There is no index to update or cache to trust.

Use the ID as printed. Catalog names include `mace-omat-0-medium`,
`nequip-oam-s` and `sevennet-mf-0`. Other readable inputs get `sha256:`
followed by the full digest. A unique prefix of at least eight hex digits after
`sha256:` also works. Use full IDs in scripts. A filename or family alone
doesn't select a model. Byte-identical copies share one entry with all their
paths. Renaming a standalone file preserves its identity. Changing its contents
changes the digest. Ambiguous selectors fail with the possible full IDs.

Keep a weight directory together. MOSAIC supports `model.safetensors`,
`pytorch_model.bin`, and JSON indexes with a `weight_map` pointing to
regular files in the same directory. The index can have an arbitrary filename.
The library reports each bundle once, including its optional `config.json`.
The existing bundle digest includes member names and hashes, so renaming an
index or changing a shard or configuration can change the ID. Use one layout
per bundle directory. Incomplete bundles have a diagnostic.

### What the header can tell you

Use `mosaic identify PATH` for a file or bundle, `mosaic models info ID`
for an inventory entry, or press **i** on the selection in the terminal.
In Python use `mosaic.identify(path)` or `mosaic.models.discover(folder)`.
The probe reports a backend only when it has one candidate. Choosing a
family explicitly cannot override conflicting evidence or supply missing
parameters.

| Architecture | Meaning and next step |
| --- | --- |
| `embedded` | A recognized container carries a model or constructor. Check the actual graph and fitted tensors by planning with a trusted file. |
| `required` | The parameters lack a usable architecture. Read `reason` and supply the original constructor or matching template as indicated. |
| `unsupported` | MOSAIC recognizes the family but cannot use this export. Obtain a supported local energy model. |
| `unknown` or absent | The probe has insufficient evidence. Check the source format and the reported candidates. |

The probe reads archive member names, scalar extras, bounded JSON and
pickle opcodes. It tracks dictionary boundaries to inspect model keys
separately from unrelated optimizer and scheduler data. It never resolves
pickle globals or calls reducers. Torch headers and JSON have a 4 MiB
inspection budget. Nested NPZ inspection accepts at most 64 MiB of
expanded container data and reads directory names without loading arrays.
Unusual serializers, incomplete headers, ambiguous signatures and missing
metadata may require a new export. A file extension, directory name or
catalog digest never supplies an adapter.

Supported training wrappers include `model`, `state_dict`, `model_state_dict`,
`model_state`, `network_state_dict` and `weights`. The loader accepts one
unambiguous payload and a matching `config`, `model_config`, `model_args`
or `model_kwargs`. For Lightning `state_dict` files, explicit `model_config`,
`model_args` or `model_kwargs` under `hyper_parameters` or `hparams` can
provide the constructor. Keep these fields separate from trainer options.
It handles uniform `module.`, `_orig_mod.`, `model.` and `net.` prefixes.
The reconstructed state must match the native model's keys, shapes and
values. TACE and TECE have their own `cfg` layout.

### Legacy NequIP and Allegro

| Detected format | Action |
| --- | --- |
| `nequip-legacy-torchscript` | Load a trusted, unfrozen deployment with the NequIP extra. The probe checks type order and a positive cutoff against the exporter version or NequIP code layout. Older exports may omit `model_dtype`. |
| `nequip-legacy-state` | Use a separately trusted deployment of the matching legacy architecture as a template, or deploy with the original software and resolved training parameters. |
| `nequip-npz` | The configuration and nested NPZ layer names identify a different parameter layout. Use its training runtime or provide a compatible differentiable export. |
| `nequip-torchscript`, `nequip-package`, `lightning` | Existing supported modern formats. Use `--model-key` for multi-model packages and `--species-map` when model types differ from chemical symbols. |

Legacy scripts must expose a supported local sequence of named layers,
a consistent radial cutoff, a scalar energy scale if present, and an
additive sum of atomic energies. Custom operations, frozen graphs with
lost layer names, global shifts and nonfinite parameters are rejected.
The adapter uses the scripted layers and promotes explicit internal dtypes.
It cannot convert legacy scripts to the portable graph format.

State keys alone do not encode the training type order, geometry,
activations or normalization. The original YAML may still contain
`auto` values computed from a dataset. MOSAIC does not run training
pipelines or infer these quantities from a tensor shape. A legacy
template must match even details that cannot be verified from the state.
For older Allegro fits that omit both nonparametric channel maps, MOSAIC
can take the two `MakeWeightedChannels._rtoi` buffers from that deployment.
The conversion record lists the buffers and the deployment digest.
Missing learned parameters still fail the strict state check.

### Native MACE models

A trusted native module loads into CPU memory first. This includes
TorchScript programs embedded by e3nn 0.4.4. The adapter restores older
scalar `avg_num_neighbors` values as float64 buffers before MACE 0.3.17
can cast them to the weight dtype. Existing tensor buffers retain their
saved values. MOSAIC then moves the model to the requested device. A
request for an unavailable GPU fails explicitly. `mosaic describe`
reports counts under `restoration` for this path. These counts are
separate from the architecture identity checked by `validate`.

For a pre-buffer state dictionary missing **all** neighbor averages,
use the matching original template or set `avg_num_neighbors` in the
constructor JSON to a list of the exact positive values in layer order.
A single assumed value, a partial list or a partially missing set of
buffers cannot recover the fit. A value already rounded before saving
cannot be restored to its earlier precision.

### Compiled MACE models

Use `mosaic identify path/to/fit.model` to inspect a single file or scan its
folder in the terminal. A supported compiled MACE export appears as
`mace-torchscript`. Keep the file intact. MOSAIC reads embedded JSON under
`config.json`, `config.yaml` or `config.yml`. The latter two names come from
older exporters that wrote JSON. Arbitrary YAML is unsupported.

If the name changes, MOSAIC can also recognize a single matching JSON
configuration in a MACE TorchScript archive's extra files. The search is
limited to 4 MiB. If the configuration is missing or ambiguous, use the
original checkpoint or re-export with a single embedded configuration.

Loading requires the MACE runtime and authorization described below.
Choose an energy head explicitly for a multi-head fit. MOSAIC restores
older per-layer normalization values from the saved attributes and verifies
the reconstructed tensors. Check the `conversion` record in `mosaic describe`
for the metadata filename and any migrated attributes.

## Private fits and authorization

In the **0.7.6 terminal**, choose your fit and press **Enter** on
**Load model and plan**. Add an original configuration or template only
when the model needs it. No checksum entry or separate approval is required.
Review the plan and choose **Build IFCs**. MOSAIC checks that the inputs
still match the plan. If you replace a file, rescan and make a fresh plan.
The terminal saves no list of trusted files.

**Only load models and templates you trust.** Some native formats can run
code. The automatic file check detects changes and cannot establish who made
a model. Listing and basic inspection read headers and distribution metadata
without running the checkpoint or importing a model runtime.

For **scripts**, use `--trust-checkpoint` or `trust_checkpoint=True` with
your own fit. For example, set `MODEL` to the path to your local MACE file.

```sh
mosaic plan cell.extxyz --checkpoint "$MODEL" --trust-checkpoint --summary
```

For a reproducible check against a known file, use the provider's full
SHA-256, including for bundles. Set `FIT_ID` to the ID from the inventory
and `TRUSTED_SHA256` to the expected digest.

```sh
mosaic describe --model "$FIT_ID" --sha256 "$TRUSTED_SHA256"
mosaic plan cell.extxyz --model "$FIT_ID" --sha256 "$TRUSTED_SHA256" --summary
```

Existing catalog pins still apply. A supplied digest must always match.
In scripts, TACE requires a catalog pin or trusted digest. Before the
adapter loads anything from the selected file, the loader compares its private
snapshot with the selected identity and applies the usual authorization checks.
A changed selection fails even with the override.

PyTorch state and training dictionaries use restricted weights loading
with no automatic retry through an unrestricted pickle loader. MOSAIC
also checks the trainer metadata and runs a restricted read before calling
the native NequIP Lightning loader. Older
SevenNet configs use a fixed set of NumPy float array types in the
authorized SevenNet path. If restricted loading rejects a custom object,
export a plain tensor dictionary and its constructor. Full native modules,
TorchScript and native package or Lightning loaders can execute code.
Authorization remains necessary even for a recognized family.

In scripts, repeat the relevant options for every command. Bare weights need the original
architecture from embedded metadata, `--config` or `--template`. A template has
separate authorization via its catalog pin or `--template-sha256`.
Use the existing `weights` extra for safetensors. Allegro models use the
NequIP adapter and additionally need the `allegro` extra. Keep model families in
separate environments when their package pins conflict. The `prophet`
extra needs a separate hash-pinned prophet-mlip installation. See
[model setup](../README.md#use-your-own-model) and `mosaic backends`.

For example, use only one of these commands for the same bare weights.

```sh
mosaic plan cell.extxyz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" \
    --config original-constructor.json --summary
mosaic plan cell.extxyz --checkpoint "$MODEL" --sha256 "$TRUSTED_SHA256" \
    --template "$TEMPLATE" --template-sha256 "$TEMPLATE_SHA256" --summary
```

In Python, pass the native model as the template. Each file is authorized
separately. The template is copied before loading the fitted values.

```python
import os
import mosaic

template = mosaic.load_backend(os.environ["TEMPLATE"], trust_checkpoint=True)
fit = mosaic.load_backend(
    os.environ["MODEL"], trust_checkpoint=True, template=template.model
)
print(mosaic.plan("cell.extxyz", fit))
```

For CHGNet, obtain the exact training `model_args`, including graph
cutoffs, composition model and readout. For MACE retain the species order,
interactions, irreps, head order and normalizations. A SevenNet export
with a Born effective charge head needs a supported energy-only training
checkpoint. The frozen SevenNet deployment path cannot provide the
required second derivatives.

| Selection | Example |
| --- | --- |
| Multiple MACE energy heads | `--head my-head` |
| Multiple SevenNet fidelities | `--model sevennet-mf-0 --modal PBE` |
| Multiple NequIP models or custom types | `--model-key fit --species-map '{"Si":"siliconSite"}'` |
| Ambiguous header | `--backend mace` if that is the intended candidate |

The adapter checks the actual choices at load time. The library never chooses
a head, modality, model key or chemical mapping by file order. A direct
`--checkpoint PATH` bypasses the library. Select either a checkpoint or a
library model. With neither selector, the existing `MOSAIC_CHECKPOINT` and
family checkpoint variables still work. The historical weight-free TACE
estimate remains available when no model or options select a loaded plan.

## Planning and building in Python

```python
import mosaic
from mosaic import models

print(models.model_directory())
for entry in models.discover():
    print(entry.model_id, entry.family, entry.runtime, entry.missing_dependencies)

entry = models.resolve("mace-omat-0-medium")
backend = entry.load(device="cpu")
forecast = models.plan("POSCAR", backend)
print(models.execution_report(forecast)["planned_engine"])
fc = mosaic.calculate("POSCAR", backend)
print(models.execution_report(fc)["actual_engine"])
fc.save("fc.npz")
```

Pass `model_dir=...` to `discover`, `resolve` or `models.load` to override
the location. `models.load(ID, **options)` combines resolution and loading.
`entry.load(sha256=..., head=...)` accepts the normal loader options, including
a live template. Reuse the returned backend unchanged. `models.plan` calls
`mosaic.plan` and includes the ID, digest and architecture in the forecast.
For a live model use
`mosaic.load_backend(model=module)` as before.

A successful plan checks a specific crystal, restored model and device.
It runs the existing planner once and computes no trial IFCs. A build checks
again. Memory availability can change. The completed archive's
`fc.metadata["engine"]` is authoritative. The library follows the same
content-detected defaults as `--checkpoint`. Explicit `--backend`,
`--engine`, `--row-batch`, `--mace-fast` and workspace limits retain their
[existing semantics](../README.md#which-engine-ran).

- `--acceleration auto` lets the planner choose a route. A fallback reason
  explains why it kept an ordinary engine. For example, on CPU the planner
  can keep the MACE polynomial engine.
- `--device auto` and `device="auto"` choose the current visible CUDA device
  when possible and otherwise select CPU before the model is constructed.
  Loading or execution errors do not cause the model to be retried on CPU.
- `--device cuda:0` chooses a device. Ordinary PyTorch differentiation can run
  on CUDA. The specialized full-list CUDA path has additional requirements.
  Use `--acceleration cuda` to require it. Strict requests fail if ineligible.
- `--acceleration off` disables acceleration planning. To explicitly request
  ordinary automatic engine selection, also pass `--engine auto`.

### CPU selection

Automatic selection checks the restored operators and the input structure
for each build. The following CPU methods currently require one PyTorch
thread. The planner leaves the thread count under your control. An
applicable translation cover can still reduce a repeated input first.

| Actual engine | Additional metadata when selected | Work |
| --- | --- | --- |
| `omat` | `edge_derivatives` is `cpu` or `torch` | Differentiate angular and radial features separately in a two-layer density model. The first value uses the C contraction and the second uses PyTorch. |
| `omat` | `site_batch`, `site_layers`, `site_variant` | Combine first-layer contractions for groups of like elements with equal support sizes. |
| `packed` | `fused_scatter` is true | Accumulate messages directly into receiver slots for the qualified 320-to-192 NequIP layout. |
| `omat` | `symmetry_method`, `group`, `orbit_sites`, `orbit_edges` | Use exact Cartesian sign changes to evaluate representative sites and directed edges, then return every signed image block. |

Inspect these fields in `mosaic.plan(atoms, backend)` or `fc.metadata`
after `fc = mosaic.calculate(atoms, backend)`. For both CPU and CUDA,
`mosaic.models.execution_report(result)` and the CLI's `--json` output
include these fields and a short `optimization` label when the planner
selects one of these methods. The terminal shows that label under
**Optimization**. Press **f** for the recorded details. The build checks
eligibility again, so its report describes the calculation that ran.
A compatible personal fit
can qualify. Contractions use the weights of the loaded model. The layout
and graph limits are conservative, so other compatible models continue to
use the existing engines.

For MACE, the split applies to low coordination in the range measured on
finite strips. Regular four-neighbour networks retain ordinary OMAT. The
symmetry method applies separately to dense inputs. It verifies the angular
couplings in the model, the species, the site permutation and each signed
edge transformation.
There is no tolerance for nearly symmetric positions. A perturbation can
reduce the usable group or remove it entirely. If verification fails, the
planner keeps ordinary OMAT. The stored table and both phase conventions
are the same for all these methods.

When building a Linux x86-64 or AArch64 wheel from source, a C11 compiler
and a compatible linker can add a small optional CPU library. It has no
Python or PyTorch binary interface. Installation can proceed without it.
In that case the eligible split uses PyTorch, site contractions remain
serial, dense MACE keeps ordinary OMAT and NequIP retains its existing
selection. The NumPy IFC reader and phonon solver are independent of this
library.

### CUDA selection

With `device="cuda:0"` and automatic engine and acceleration selection,
the existing CUDA planner can make three further choices. These use
FP64 and run independently of the optional CPU library. The planner
checks the actual model, graph and available memory on each call.
It only considers these choices on the supported CUDA stack, with
default workspace and host table limits.

| Actual engine | Metadata in the plan and returned table | Work |
| --- | --- | --- |
| `gpu-mace` | `symmetry_method="signed-joint-links"`, `signed_transform="cuda-gather"`, `group`, `orbit_sites`, `orbit_edges` | In eligible dense five-site cells, differentiate representatives, expand the signed factors and assemble all image blocks on the GPU. |
| `gpu-mace` | `edge_derivatives="torch-cuda"` | Split angular and radial derivatives on full bond lists in the measured strip and small dense ranges. On narrow supports, `site_batch` and `site_layers` identify grouped contractions. |
| `gpu-nequip` | `fused_scatter="cuda-receiver-lists"` | Prepare the two receiver maps together for eligible seven- and eight-site cells and use the 320-to-192 scalar CUDA scatter. |

The two MACE choices are separate. The signed route checks the species,
exact image permutations and stored angular tensors before using a sign
change. Slight displacements can break the symmetry. Ineligible cells
keep the ordinary CUDA calculation. Explicit `acceleration="cuda"`
still requests the original full-list kernels. With automatic selection,
a small NequIP cell may retain the translated graph on the selected
device. Inspect `engine`, `device` and `acceleration_fallback` as well as
the fields above.

The first build in a process includes any necessary runtime compilation.
This can make a single signed build slower than a full-list build.
The CUDA planner reconstructs image maps and checks the loaded weights
even on subsequent calls.

## Checking GPU visibility

Run `mosaic devices` in the environment containing your model runtime.
The report names the Python interpreter, the installed PyTorch build and
each CUDA device visible to that process. On a one-GPU laptop, the only GPU
choice should be `cuda:0`. A job scheduler can expose one physical card under
that same logical name, even when a host has several cards.

`mosaic.device_info()` returns the same inventory as the `result` object from
`mosaic devices --json`. The `default` field is the preferred model device for
automatic placement. Each entry in `cuda` contains its logical `device`, GPU
`name`, compute `capability` and `max_phonon_atoms`. The size limit applies to
the saved-table CUDA solver. It does not restrict model size. Discovery does
not test model compatibility or reserve GPU memory for the calculation.

When only CPU appears, check `status` and `reason`. A missing or CPU-only
PyTorch installation requires a different environment or a CUDA-enabled
build. If the GPU is hidden, check the job allocation or
[`CUDA_VISIBLE_DEVICES`](https://docs.pytorch.org/docs/2.10/cuda_environment_variables.html).
If the status is `incompatible`, the GPU architecture falls outside the
[targets in that PyTorch build](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.get_arch_list.html).
MOSAIC checks for a matching CUDA binary or
[forward-compatible PTX](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).
If PyTorch cannot initialize CUDA, check the driver and the selected runtime.
The terminal uses the environment selected with **e**. In an SSH session
that is the remote environment. Changing environments refreshes both menus.

## CLI JSON contract

Add `--json` to `devices`, `models list`, `models info ID`, `plan` or `build`.
Stdout contains one UTF-8 JSON object. Logs and warnings go to stderr.
The flag takes precedence over `--summary`. Without the flag, plan and build
retain their usual detailed reports or compact summaries.

The envelope contains `schema` (`mosaic.cli/1`), `command` (for example
`models list`), `ok`, `result` and `error`. Success returns status zero and
a null error. Handled failures return status 2, null result and an
error with `code`, `message` and `hint`. Branch on the code. Values include
`model_not_found`, `ambiguous_model`, `unreadable_model`, `backend_mismatch`,
`model_changed`, `authorization_required`, `digest_mismatch`, `missing_dependency`, `device_unavailable`,
`architecture_required`, `unsupported_format`, `ineligible`, `memory_limit`, `invalid_argument`, `invalid_archive`,
`path_not_found`, `output_exists`, `io_error` and `execution_error`.

### Inventory records

Both commands return `model_dir` and either `entries` (list) or `entry` (info).
Optional unknown values are null. Empty arrays mean no items were reported.

| Fields | Meaning |
| --- | --- |
| `model_id`, `display_name`, `paths` | ID, readable label and absolute locations. The first equivalent copy is selected. An `unreadable:` ID hashes the relative path for inspection only. |
| `sha256`, `sha256_kind`, `members` | File or bundle digest, kind (`file` or `bundle`) and relative bundle member names. |
| `family`, `format`, `candidates`, `selection_flags` | Content probe, possible adapters and applicable options. |
| `architecture`, `metadata` | Header assessment and optional format details, including legacy NequIP type names, cutoff and training version when available. |
| `recognition`, `reason` | `catalogued`, `recognized`, `weights`, `ambiguous`, `unrecognized` or `unreadable`, with a diagnostic when applicable. A recognized header does not guarantee a loadable architecture. |
| `authorization` | `catalogued`, `required`, `sha256_required` (private TACE) or `unchecked`. The scan grants no permission. |
| `runtime`, `packages`, `missing_dependencies`, `extras` | `installed`, `missing` or `unchecked` based on distribution metadata, with versions, missing package names and installation extras. Runtime compatibility is checked later. |
| `eligibility`, `planned_engine`, `actual_engine` | `unchecked` and two nulls during discovery. |

### Execution records

| Fields | Meaning |
| --- | --- |
| `model_dir`, `model_id`, `sha256`, `sha256_kind`, `backend`, `variant` | Library location if used, restored identity, adapter and applicable choices such as `head`, `modal`, `model_key`, `species_map` and `convention`. |
| `device_requested`, `device`, `acceleration_requested`, `engine_requested`, `engine_setting` | Requested device, loaded device, requested acceleration, explicit engine flag (null when omitted) and effective loader setting. |
| `eligibility`, `planned_engine`, `actual_engine`, `execution_kind` | `eligible` concerns only the returned route. Plan fills only the planned engine, build only the actual one. Kind is `cpu`, `ordinary_cuda` or `specialized_cuda`. The weight-free estimate stays `unchecked` with null engines and kind. |
| `row_engine`, `subengine`, `release_engine`, `engine_reason` | Planner or build details when available. The CUDA planner may name the ordinary engine it considered in `release_engine`. |
| `acceleration_status`, `acceleration_reason`, `fallback_reason`, `mace_fallback` | Planner status (`selected`, `off`, `skipped`, `fallback` or `unchecked`) and any explanation. The MACE-specific reason is also available separately. |
| `atoms`, `edges`, `cutoff_gap_A_capped`, `memory` | Structure and graph counts, capped distance to cutoff in Å and available estimates in bytes. `output_bytes` covers padded IFC storage. CUDA fields can include `estimate_bytes`, `admission_bytes`, `budget_bytes`, `host_table_bytes` and `phase_estimates_bytes`. Estimates are not measured peak memory. |
| `output`, `diagnostics` | Build only. Requested archive path, atom and translation counts, `asr_eV_A2` and `reciprocity_eV_A2` in eV/Å² and `fmax_eV_A` in eV/Å. The archive retains the signed image blocks and forces. |

See real CPU responses for [listing](../examples/models_list.json),
[planning](../examples/models_plan.json), [building](../examples/models_build.json)
and [a refused strict CUDA request](../examples/models_error.json). These use
MACE-OMAT and the [four-atom example](../examples/la.extxyz). The example
library path replaces the temporary location used in the checks.
