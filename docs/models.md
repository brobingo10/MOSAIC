# Using a local MLIP library

Put your checkpoints in a directory you choose. For a catalogued MACE-OMAT
checkpoint, use a fully periodic ASE-readable structure. Scripts default to CPU with automatic engine
selection. The terminal prefers CUDA when available.

```sh
mosaic setup ~/my-potentials
mosaic env mace --create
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

## Model environments

Choose a model in the terminal or pass `--model ID` or `--checkpoint FILE`
to a model command. MOSAIC checks the current interpreter, trusted venvs
and its own environments. It uses the same MOSAIC code in the chosen Python.
Scanning a folder never installs packages or loads weights.

- Already have venvs? Run `mosaic setup --env-root ~/venvs` once. Supply a
  venv or a folder containing venvs. Only register locations you trust.
  MOSAIC can run the Python interpreters there.
- For a missing runtime, choose **Set up and use** or accept the interactive
  CLI prompt. For scripts and JSON, run `mosaic env ID --create` first.
  Use `mosaic env ID` to see which Python will run. A family such as `mace`
  also works. Use `allegro` for Allegro exports without a visible family hint.
- Setup installs packages into a new venv under `$XDG_DATA_HOME/mosaic/envs`.
  PyTorch can require several GB. On Linux x86-64, automatic setup picks
  CUDA 12.8 when the NVIDIA control device is present and CPU otherwise.
  Other systems use pip's default wheels. Use `mosaic setup --torch cpu`
  or `--torch cu128` for future setups.
- `mosaic setup --show` lists preferences. `--reset-envs` forgets trusted
  locations and `--reset-model-dir` forgets the folder. Neither deletes files.
  Set `MOSAIC_ENV=current` to keep CLI commands in the current interpreter.
  The Python API always stays in the calling process.

## Finding a checkpoint

The first applicable location wins.

1. Pass `--model-dir PATH` after `models list`, `models info ID` or on the
   command that uses `--model ID`.
2. Set `MOSAIC_MODEL_DIR`.
3. Use the default saved by `mosaic setup PATH` in
   `$XDG_CONFIG_HOME/mosaic/config.json` (normally `~/.config/mosaic/config.json`).
4. Use `$XDG_DATA_HOME/mosaic/models`, normally `~/.local/share/mosaic/models`.

Setup creates a missing folder. The listing shows the effective directory, which may be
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

### Choose a MACE energy head

When a MACE fit lists multiple heads, **Build settings** starts on
**Energy head**. Use **←** and **→** or click the arrows to cycle through
names in model order. **Enter** advances to the next head. Press **Tab**
to focus **Load model and plan**. Changing heads requires a new plan.
Single-head fits use their only head automatically. A fixed head is eligible
for optimization even when the file contains several heads. MOSAIC uses
its output, mask, offset and scaling throughout the calculation.

The selected head determines which energy function MOSAIC differentiates for
forces and IFCs. Use the head for your intended training target. A name such
as `Default` has no special priority. Head selection applies only to MACE.
SevenNet uses `--modal` and NequIP uses `--model-key` where applicable.

Use `mosaic models info ID` or `mosaic identify PATH` to inspect available
names. In Python, read `mosaic.identify(path).get("metadata", {}).get("heads")`.
Pass the exact name as `--head NAME` to both `plan` and `build`, or as
`head="NAME"` to `mosaic.load_backend`.

Some checkpoints only reveal their heads when a matching architecture or
template is loaded. Leave the field blank and choose **Load model and plan**
for a trusted fit. If a choice is needed, the terminal returns to the
**Energy head** field with the available names. With a 1.0.0 CLI, names
appear only after an explicit load. If that CLI cannot report plain quoted
names, enter the exact name from the model provider.

## Private fits and authorization

In the terminal, choose your fit and press **Enter** on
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
fit = mosaic.load_backend(os.environ["MODEL"], trust_checkpoint=True, template=template.model)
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

### TACE precision

Use the default `convention="native"` for TACE validation. The adapter
promotes checkpoint buffers to FP64. Use `--convention legacy` only to
reproduce the MOSAIC 0.1 constants. Native-energy validation requires the
native convention. Keep these results separate.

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
for each build. All of these methods work with one or more PyTorch CPU
threads. An applicable translation cover can reduce a repeated input first.

| Actual engine | Additional metadata when selected | Work |
| --- | --- | --- |
| `omat` or `product` | `edge_derivatives` is `cpu` or `torch` | Differentiate angular and radial features separately in a two-layer MACE model. The first value uses the C contraction and the second uses PyTorch. |
| `omat` | `site_batch`, `site_layers`, `site_variant` | Group receivers with equal support sizes. First-layer groups also share an element and a composed projection. The second layer reuses angular coefficients for incoming links. |
| `omat` | `reduced_polynomial` is true | Reuse equal monomials of the fitted coupling tensors in a split build. |
| `packed` | `fused_scatter` is true | Accumulate messages directly into receiver slots for the qualified 320-to-192 NequIP or SevenNet layout. |
| `omat` | `symmetry_method`, `group`, `orbit_sites`, `orbit_edges` | Use exact Cartesian sign changes to evaluate representative sites and directed edges, then return every signed image block. |

Inspect these fields in `mosaic.plan(atoms, backend)` or `fc.metadata`
after `fc = mosaic.calculate(atoms, backend)`. For both CPU and CUDA,
`mosaic.models.execution_report(result)` and the CLI's `--json` output
include these fields and a short `optimization` label when the planner
selects one of these methods. The terminal shows that label under
**Optimization**. Press **f** for the recorded details. The build checks
eligibility again, so its report describes the calculation that ran.
A compatible personal fit can qualify. Contractions use the weights of the loaded model. The layout
and graph limits are conservative, so other compatible models continue to
use the existing engines.

For `acceleration="rows"`, MOSAIC differentiates the native scalar energy
on a translated graph. Use `engine="graph"` and an optional `row_batch`
to group derivative probes. Exact symmetry and graph limits still apply.
A finite TACE or TECE neighbor limit must accommodate every edge.

For MACE, the planner can split a complete list of directed bonds in
crystals, irregular cells and finite strips. The derivative packet size
depends on the angular layout. First-layer grouping also depends on how
many sites share a species and a support width. `site_transport` and
`site_polynomial` identify incoming links and a monomial expansion when
the corresponding CPU contractions are available. Compatible tensor
products can use PyTorch for the split with other channel widths. When
there are fewer channels than sender components, the split measures
the angular operator in several groups.

For larger CPU calculations, `bond_packet_edges` reports the maximum
number of incoming bonds processed together in each layer when computing
message derivatives at the receiver. `sender_table_rows` reports the
size of a shared first-layer tangent table when reuse pays for packing it.

The symmetry method checks the angular couplings, species, site
permutations, physical bond vectors and signed images. It weighs the
contractions saved by site, bond and image orbits against reconstruction
work. `signed_work` records these counts. There is no tolerance for nearly
symmetric positions. A perturbation can reduce the usable group or remove
it entirely. Even when the proof fails, the independent full-list split
can qualify. Otherwise the planner retains ordinary OMAT.

NequIP and SevenNet accumulation depends on the number of physical sender rows reached
through all directed edges. The CPU kernel evaluates local and edge inputs
separately, checks its linear action against native differentiation and
projects one packet of receivers at a time. The plan and IFC metadata give
the estimated working bytes in `fused_work_bytes` and the maximum sites
per packet in `fused_packet_sites`. The estimate excludes the loaded model
and runtime. The planner separately checks the sizes of the padded arrays.
On smaller scalar-output models, `active_endpoints` indicates that local
and edge inputs feed the ordinary variable-width packed contraction.

A translation cover for either model requires an exact smaller period
and a verified image lift within the planning budget. All methods preserve
the physical table and both phase conventions.

#### Thread settings and reporting

Choose a thread budget for the process before starting work. For example,
use `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` in the shell or call
`torch.set_num_threads(4)` before running PyTorch operations in Python.
MOSAIC reads the current intra-op budget on each call and leaves it
unchanged. For several processes sharing a node, budget cores per process.
Small structures often finish faster with fewer threads.

From a source checkout, compare warmed builds of your own structure in
fresh processes. This example uses a trusted local MACE checkpoint and a
job with at least eight cores available.

```sh
for threads in 1 2 4 8
do
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1 \
        python -m examples.cpu_threads cell.extxyz my-potentials/mace-omat-0-medium.model
done
```

The example times `mosaic.calculate` after loading the model and performing a
warm-up build. Pass `--validate` to compare the result to derivatives of the
upstream energy. That separate calculation can take much longer and require
substantially more memory.

For the methods in the table, `cpu_threads` in the plan and the build is
the configured PyTorch count. When a native contraction ran, the build
also records `native_threads`, the largest OpenMP team that entered one
of those contractions, including the calling thread. This is a maximum for
the native calls only. PyTorch schedules its own tensor operations.

The optional library can reuse the GNU OpenMP runtime already loaded by
PyTorch. It splits independent edges, sites or destination slots among
workers, retaining the accumulation order for repeated contributions to
a slot. It requests at most 64 workers and never more than the current
PyTorch and OpenMP limits. Small calls, nested parallel regions and
systems without that runtime use the serial native kernel. The final
signed image lift also runs serially. No extra thread pool is created.

When building a Linux x86-64 or AArch64 wheel from source, a C11 compiler
and a compatible linker can add a small optional CPU library. It has no
Python or PyTorch binary interface. Installation can proceed without it.
Without this library, the eligible full-list split uses PyTorch, site
contractions remain serial and the CPU signed and fused methods are
unavailable. The NumPy IFC reader and phonon solver are independent of
this library.

### CUDA selection

With `device="cuda:0"` and automatic engine and acceleration selection,
the existing CUDA planner can make three further choices. These use
FP64 and run independently of the optional CPU library. The planner
checks the actual model, graph and available memory on each call.
Bare `cuda` binds to the current logical device at model load. The build
uses that device's current PyTorch stream and restores the caller's device.

| Actual engine | Metadata in the plan and returned table | Work |
| --- | --- | --- |
| `gpu-mace` | `symmetry_method="signed-joint-links"`, `signed_transform="cuda-gather"`, `group`, `orbit_sites`, `orbit_edges` | Differentiate representatives, expand the signed factors and assemble every image block on the GPU. |
| `gpu-mace` | `edge_derivatives="torch-cuda"` | Split angular and radial derivatives on full bond lists. When grouping pays for padding, `site_batch` and `site_layers` identify the grouped contractions. |
| `gpu-nequip` | `fused_scatter="cuda-receiver-lists"` | Construct both receiver maps together. Stream the sender action if the padded rows exceed one angular tile. |

The full-list and split MACE methods accept compatible residual and
density interactions, optional ZBL and a final readout alone or with an
earlier linear readout. The signed and incremental methods still require
the two-readout density layout with ZBL. SevenNet can use a fixed
modality with native one-hot inputs.

Both MACE routes can split angular and radial derivatives. On the signed
route, `representative_derivatives` describes the differentiation of the
independent bonds. Exact image and model checks apply here too. The
full-list route sizes message packets, site batches and Gram tiles
separately. `site_panel_rows` gives the maximum number of padded image
slots per message packet. Both grouped MACE and NequIP can use a dense
or sorted receiver index, reported in `receiver_index`. Planning accounts
for host indexing scratch and additional device storage separately.
If the terminal shows **Optimization skipped**, check the reported
engine and device. An ordinary CUDA build still runs on the GPU.
`optimization_declines` records individual optional methods that failed
preflight when available. Explicit `acceleration="cuda"`
still requests the original full-list kernels. With automatic selection,
a small NequIP cell may retain the translated graph on the selected
device. Inspect `engine`, `device` and `acceleration_fallback` as well as
the fields above.

To allow the optimizations with a budget, keep both selectors on auto.

```python
import mosaic
from mosaic import models

backend = mosaic.load_backend(
    "mace",
    checkpoint=checkpoint,
    device="cuda:0",
    engine="auto",
    acceleration="auto",
    workspace_bytes=1 << 30,
    host_table_limit=1 << 30,
)
planned = models.execution_report(mosaic.plan(atoms, backend))
fc = mosaic.calculate(atoms, backend)
completed = models.execution_report(fc)
```

In CLI JSON and Python reports, `execution_kind="specialized_cuda"` identifies
the compiled IFC path. Check `cuda_route` for `signed`, `split`,
`receiver_lists` or `full_list`. Only a selected optimization has an
`optimization` label. The original full lists can have an
`optimization_reason`, for example when the extra workspace does not fit.
`ordinary_cuda` denotes ordinary PyTorch differentiation on the same device.
An automatic fallback includes `fallback_reason`. A requested CUDA device
never silently becomes CPU. Execution errors and out-of-memory failures
propagate without a retry.

The planner admits the full-list schedule first. It adds the extra cost of
an optional method only when that method fits. An explicit device workspace
or host table limit requires a priced build, including when NVRTC is
unavailable. A rejected budget raises `MemoryError`. Compare
`memory.admission_bytes` with `memory.budget_bytes`. The workspace estimates
include a margin for transient tensors and exclude already-live allocations.
They cannot guarantee space in a fragmented allocator or reserve free memory
against other processes. `host_table_limit` covers the dense output and
validation arrays plus any optional receiver or signed index tables.
Compare `memory.host_admission_bytes` with that limit. The model and CPU
support graph are separate.

#### IFC runtime checks

For native MACE and NequIP, the GPU must be usable by PyTorch, have
32-thread warps and support [double-precision atomic addition](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#atomicadd)
(compute capability 6.0 or higher). The installed
[NVRTC](https://docs.nvidia.com/cuda/archive/12.8.2/nvrtc/index.html)
must compile the bundled sources for that exact `sm` target. The driver
must load the binary and support each kernel's launch width. The compiler
can differ from the CUDA version used to build PyTorch. Inspect
`cuda_runtime` for the selected target, driver API, NVRTC, PyTorch and CUDA
build. GPU discovery alone cannot establish eligibility.

For these two adapters the specialized CUDA IFC path accepts PyTorch
2.9.1, 2.10.0 and 2.11.0. The release extras still install 2.10.0.
Tests on the RTX 5090 covered CUDA 12.8 builds of all three and the
CUDA 13.0 build of 2.10.0. Other GPU architectures need local numerical
qualification. Keep native MACE 0.3.17 with e3nn 0.4.4 and NequIP 0.19.2
with e3nn 0.6.0 in separate environments.
Use eager FP64 differentiation with autocast, inference mode and stream
capture off. Atomic sums can vary in their last bits, so deterministic
algorithms mode excludes the specialized kernels. SevenNet and TACE retain
their original capability 12.0 and PyTorch 2.10.0 with CUDA 12.8 checks.
The incremental cache and [saved-table solver](phonons.md) have independent
qualification rules.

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
These responses use four CPU threads and the portable PyTorch contraction.
The optional C kernels can change the reported optimization details.
