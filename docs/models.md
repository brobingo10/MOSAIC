# Using a local MLIP library

Put your checkpoints in a directory you choose. For a catalogued MACE-OMAT
checkpoint, use a separate Python environment and a fully periodic
ASE-readable structure. CPU and automatic selection are the defaults.

```sh
python -m pip install 'mosaic-ifc[mace]'
export MOSAIC_MODEL_DIR="$HOME/my-potentials"
mosaic models list
mosaic models info mace-omat-0-medium
mosaic plan POSCAR --model mace-omat-0-medium --summary
mosaic build POSCAR fc.npz --model mace-omat-0-medium --summary
mosaic inspect fc.npz --summary
```

Choose a new output path for each build. To use a visible GPU, add
`--device cuda:0` to both plan and build. These commands never fetch weights.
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

**Loading can execute code.** Listing and basic inspection use headers and
distribution metadata. They never unpickle a checkpoint, import an ML
framework, install software, download weights or allocate a GPU. A scanned
digest identifies content and cannot establish trust. Obtain a full trusted
SHA-256 independently, including for bundles. For example, set `FIT_ID` to
the ID from the inventory and `TRUSTED_SHA256` to the provider's digest.

```sh
mosaic describe --model "$FIT_ID" --sha256 "$TRUSTED_SHA256"
mosaic plan cell.extxyz --model "$FIT_ID" --sha256 "$TRUSTED_SHA256" --summary
```

Existing catalog pins still apply. Use `--trust-checkpoint` only to explicitly
authorize a file you trust. A supplied pin must always match. TACE forbids
the trust override and requires a catalog pin or trusted digest. Before the
adapter loads anything from the selected file, the loader compares its private
snapshot with the selected identity and applies the usual authorization checks.
A changed selection fails even with the override.

Repeat all relevant options for every command. Bare weights need the original
architecture from embedded metadata, `--config` or `--template`. A template has
separate authorization via its catalog pin or `--template-sha256`.
Use the existing `weights` extra for safetensors. Allegro models use the
NequIP adapter and additionally need the `allegro` extra. Keep model families in
separate environments when their package pins conflict. The `prophet`
extra needs a separate hash-pinned prophet-mlip installation. See
[model setup](../README.md#use-your-own-model) and `mosaic backends`.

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
- `--device cuda:0` chooses a device. Ordinary PyTorch differentiation can run
  on CUDA. The specialized full-list CUDA path has additional requirements.
  Use `--acceleration cuda` to require it. Strict requests fail if ineligible.
- `--acceleration off` disables acceleration planning. To explicitly request
  ordinary automatic engine selection, also pass `--engine auto`.

## CLI JSON contract

Add `--json` to `models list`, `models info ID`, `plan` or `build`.
Stdout contains one UTF-8 JSON object. Logs and warnings go to stderr.
The flag takes precedence over `--summary`. Without the flag, plan and build
retain their usual detailed reports or compact summaries.

The envelope contains `schema` (`mosaic.cli/1`), `command` (for example
`models list`), `ok`, `result` and `error`. Success returns status zero and
a null error. Handled failures return status 2, null result and an
error with `code`, `message` and `hint`. Branch on the code. Values include
`model_not_found`, `ambiguous_model`, `unreadable_model`, `backend_mismatch`,
`model_changed`, `authorization_required`, `digest_mismatch`, `missing_dependency`,
`ineligible`, `memory_limit`, `invalid_argument`, `invalid_archive`,
`path_not_found`, `output_exists`, `io_error` and `execution_error`.

### Inventory records

Both commands return `model_dir` and either `entries` (list) or `entry` (info).
Optional unknown values are null. Empty arrays mean no items were reported.

| Fields | Meaning |
| --- | --- |
| `model_id`, `display_name`, `paths` | ID, readable label and absolute locations. The first equivalent copy is selected. An `unreadable:` ID hashes the relative path for inspection only. |
| `sha256`, `sha256_kind`, `members` | File or bundle digest, kind (`file` or `bundle`) and relative bundle member names. |
| `family`, `format`, `candidates`, `selection_flags` | Content probe, possible adapters and applicable options. |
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
