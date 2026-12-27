# Choosing a response calculation

The **backend** reads your model. The **engine** computes the derivatives.
**Acceleration** lets MOSAIC use an eligible exact reduction or CUDA
implementation. The default device is CPU. Select a GPU explicitly with
`device="cuda:0"` or `--device cuda:0`. Automatic planning stays on that
device. A selected optimization does not guarantee a speedup.

## Read a plan

With a catalogued NequIP checkpoint in `NEQUIP_CHECKPOINT` and a periodic
structure in `cell.extxyz`, use the following commands. For other models,
see the [workflow guide](GUIDE.md#use-your-own-model).

```bash
mosaic plan cell.extxyz --backend nequip --summary
mosaic build cell.extxyz new.ifc.npz --backend nequip --summary
mosaic inspect new.ifc.npz --summary
```

```python
import mosaic

model = mosaic.load_backend("nequip")
decision = mosaic.plan("cell.extxyz", model)
print(mosaic.execution_summary(decision))
fc = mosaic.calculate("cell.extxyz", model)
print(mosaic.execution_summary(fc))
```

In a full-build plan or `fc.metadata`, read `device`, `engine_requested`
(the effective engine setting), `engine` (the selection), `acceleration`
(the requested policy) and `acceleration_status`. A translation cover also
reports the smaller calculation's `subengine`. Omit `--summary` to keep JSON.

| Status | Interpretation |
| --- | --- |
| `selected` | An eligible v0.7 route was selected for this input. |
| `fallback` | Preflight retained an ordinary engine. Read `acceleration_fallback` for the reason, such as a small graph or an incompatible operator. |
| `skipped` | Fixed controls or an adapter outside this policy bypassed the check. Read `acceleration_reason`. |
| `off` | The v0.7 policy is disabled. The earlier planner can still select a specialized engine such as `omat`. |
| `unchecked` | A weight-free TACE estimate reports only structural support. Pass a checkpoint explicitly to plan a loaded model. |

For old files the summary shows the recorded derivative description or
`unrecorded` for unavailable information. It never reruns today's policy
on a historical archive. `validate` on an archive reports the stored
coefficients' provenance. `validate --plan-only` describes the current plan.
The NumPy phonon solver runs on the CPU independently of the build device.

## Changes from rc1 and v0.6.1

The public loader, CLI and one-shot Python calls now use the same automatic
engine when a family is named or detected. This changes the default for
named MACE, NequIP and SevenNet. In rc1 those names implicitly fixed
`projected`, bypassing eligibility. A different FP64 operation order may
change low bits, memory demand and timing. Keep the original settings when
reproducing earlier work.

| Goal | Python controls | CLI controls |
| --- | --- | --- |
| Ordinary build | Omit engine and acceleration | Omit both flags |
| Previous named MACE, NequIP or SevenNet engine | `engine="projected"` | `--engine projected` |
| v0.6.1 automatic engine only | `engine="auto", acceleration="off"` | `--engine auto --acceleration off` |
| v0.6.1 behavior for the same loader arguments | `acceleration="off"` | `--acceleration off` |

Explicit engines still win. When no engine is given, the historical
defaults remain for `row_batch`, `mace_fast=True` and `acceleration="off"`.
That means projected for named legacy families and auto for detected
models. Low-level adapter constructors retain their old defaults.
Compatible private MACE fits can now select `omat` through `engine="auto"`
or `mace_fast=True` even when the newer acceleration policy is off.
Use `engine="projected"` without the fast flag to reproduce projected rows.
The TACE native and legacy precision conventions are unchanged.
`plan` without options retains the historical weight-free TACE shortcut
when no competing model is set, including the case with only
`TACE_CHECKPOINT`. Use `--checkpoint` or explicit `--backend auto`
for a real model plan.

The [checkpoint guide](COMPATIBILITY.md) covers the trust boundary.
MOSAIC itself never downloads model weights. Supply options to
the loader or to a top-level call that constructs a backend. A loaded
backend owns its settings. Keep it frozen, in evaluation mode, on one
device, and use a single owner. Do not mutate tensor storage, register
hooks or modify module attributes. Use the original engine when
instrumenting a model. A plan describes the current input and available
memory. Execution checks these conditions again.

## Controls

The CLI accepts `--acceleration`, `--workspace-bytes` and
`--host-table-limit` on plan, build and validate. Python uses underscores.
The historical `engine`, `row_batch`, `tile`, `mace_fast`, head, modality
and TACE convention options retain their meanings.

| acceleration | Behavior |
| --- | --- |
| `auto` | Select a qualified path or retain the original engine after an eligibility miss. A preflight fallback records its reason when the policy runs. |
| `off` | Run the earlier engine policy, including layout-based MACE product selection. |
| `cover` | Require a smaller exact translation cell and use its original full derivative. Automatic cover may also apply a qualified child route. |
| `joint` | Require shared local geometry differentiation for an eligible affine or TACE network. |
| `packed` | Request angular channel packing for affine message layers. |
| `point` | Require a reducing action for an affine or TACE derivative. |
| `invariant` | Require a compatible metric action and scalar field program. |
| `rows` | Experimental translated graph representative rows with a bounded graph. |
| `paired` | Experimental point or field contraction. Individual products may use full factors after the local cost test. |
| `cuda` | Require the eligible full-list CUDA path on a selected CUDA device. |

A specific request rejects ineligibility. It cannot turn an explicit
legacy engine or row batch into a different numerical method. Automatic
CPU selection has a conservative 512 MiB work estimate for lifted
responses. Translation search is bounded at 256 sites. These heuristics
are separate from total process memory. A failed derivative, inconsistent
transport or device execution error propagates without a second solve.

### Historical MACE and batching options

For named MACE, `mace_fast=True` or `--mace-fast` requests the earlier
two-stage density bond specialization with projected fallback. Inspect
`mace_engine` and `mace_fallback` in the saved metadata. When using this
switch on CPU a row batch applies to that fallback. The ordinary automatic
planner can select OMAT without this flag. See [the derivation](FORMAT.md#bond-derivatives-for-mace-omat).

`row_batch` counts sites (three Cartesian rows each) and is capped by
`tile`. A batch of one still evaluates three rows together. Some operations
lack batched second derivatives. Use the projected engine without a batch
for the original scalar loop. On CUDA use an explicit `graph`, `edge` or
`grouped` engine with a row batch. A tile limits chunks of work, never
total memory.

## Qualified scope

MOSAIC checks the loaded model, its operators, the device and the actual
neighbor graph. An independently trained model, a fine-tune, a live model
and a state restored against the correct template can all qualify. You
don't need to register a checkpoint to enable acceleration.

File authorization still comes first. For a private fit, supply a SHA-256
from a trusted training record. Keep the original type mapping, head,
modality, graph cutoffs and precision settings. Run the following commands
from the environment for your model.

```bash
mosaic plan cell.extxyz --checkpoint fit.model --sha256 "$TRUSTED_SHA256" --summary
mosaic build cell.extxyz fit.npz --checkpoint fit.model --sha256 "$TRUSTED_SHA256" --summary
mosaic validate fit.npz --checkpoint fit.model --sha256 "$TRUSTED_SHA256" --plan-only
```

Use the same model options for all three commands. Check the estimated
reference size, then omit `--plan-only` to run the independent comparison.
For bare state dictionaries, include the [template or constructor](COMPATIBILITY.md#restoring-state-dictionaries).

| Native program | CPU options | Full-list CUDA | Incremental |
| --- | --- | --- | --- |
| Eager NequIP with fixed node types and affine sender messages | cover, joint, packed, point | Native linear endpoints, scalar or per-type sender normalization | Yes |
| Local SevenNet E(3) with a fixed composition and optional fixed modality | cover, joint, packed, point | Single modality with linear self-connection and unbiased endpoints | Yes |
| Local MACE | cover, supported polynomial products or ordinary receiver | Two-stage density layout within the priced dimensions | Two-stage density layout |
| Five-layer O(3) TACE with native precision | cover, joint, point | 64-channel density gate and quadratic ACE | No |
| Additive CHGNet or MatterSim M3Gnet | cover, invariant | No | No |
| Additive PyG SchNet | cover, small graph or joint | No | No |
| TECE, Prophet, generic graph, receiver and Allegro | Original engines | No | No |

Use the optional dependency versions in `pyproject.toml`. The acceleration
policy checks PyTorch 2.10.0, the native operator versions and the frozen
FP64 state. A compatible tiny graph can still be faster with an ordinary
engine. The [regression fixtures](validation/GENERALIZATION.md) measure
agreement for specific model configurations. Each new fit needs its own
physical validation.

- **Translation** requires identical directed edge multisets for every
  translated receiver. A local MACE fit can pass this check even when its
  product or readout needs a generic engine.
- **Angular packing** requires independent multiplicity channels, complete
  weighted `uvu` paths and compatible endpoints. For example, a biased
  SevenNet endpoint can use the joint derivative. Fixed modality inputs
  have zero tangent. Point symmetry additionally checks the stored angular
  coefficients or verifies that all paths are scalar products or inner
  products. Failure of this check leaves ordinary transport available.
- **Density MACE** uses the historical engine name `omat`. It requires
  a single head, density then residual density interactions, ZBL, two
  native readouts, an affine energy scale and quadratic or cubic elemental products.
  The head name, trained cutoff and hidden width can vary. Wider layouts
  that exceed the CUDA estimate retain the ordinary product engine.
- **TACE** requires a single fidelity, fixed elemental edge features, no
  neighbor cap, five 64-channel layers with angular orders 0 through 5,
  quadratic ACE, ZBL and a final energy readout. The adapter rejects other
  layouts at load time because its baseline uses the same derivative
  assumptions. SO(2) attention uses the separate TECE adapter.
- **Invariant fields** require the native additive programs, local
  normalization and the audited radial and angular encoders. A geometry
  must also provide a usable metric symmetry.

Hardware-qualified CUDA work uses the active NVIDIA device with compute
capability 12.0 and PyTorch CUDA 12.8. Full builds require ordinary eager
execution and allow FP64 atomics with order-dependent rounding. Geometry
is differentiated before image lifting. Automatic selection avoids the
small two-layer NequIP graph case. Device builds never stack a CPU symmetry
quotient or a partial objective on the full-list kernel.

```python
from mosaic.gpu import Spectrum, forecast

from ase.io import read

atoms = read("cell.extxyz")
net = mosaic.load_backend("nequip", device="cuda:0")
print(forecast(atoms, net)["minimum"])
fc = mosaic.calculate(atoms, net)
with Spectrum(device="cuda:0", workspace_bytes=256 << 20) as solver:
    nu = solver.frequencies(fc, mosaic.mesh((8, 8, 8)))
    print(solver.last)
```

`forecast` is a strict inquiry for the accelerated layout. It reports
preferred and minimum estimates before allocating the image grid.
`workspace_bytes` on a backend limits estimated additional live CUDA work.
`host_table_limit` bounds estimated host output arrays, excluding graph
and model. Each is a positive integer in bytes. Explicit limits prevent
a fallback with unknown cost. An infeasible schedule raises `MemoryError`.
Neither estimate guarantees allocator success.

`Spectrum` is an optional eigenvalue consumer. The original
`fc.frequencies` and `fc.modes` continue to use NumPy. Use
`solver.values(h, masses)` for ordered THz² from a stack of complex128
Cartesian Hessians. Automatic mode retains NumPy for small batches,
unavailable acceleration, unsuitable budgets and orders above 96. It
uses a warp path through order 32 and cuSOLVER for larger qualified
orders. Modes `gpu`, `warp`, `library` and `numpy` force selection.
Forced configurations beyond the tested range are experimental. One
context belongs to a single stream at a time. The device budget covers
explicit buffers, excluding CUDA context and library overhead.

## Incremental construction is opt-in

Use a freshly restored qualified native backend with `engine="auto"`,
automatic batching, no explicit CUDA limits, and `acceleration="auto"` or
`"off"`. A CUDA backend needs an explicit current device index. Pass one
cache to one caller at a time.

```python
from mosaic.incremental import IFCCache

from ase.io import read

atoms = read("cell.extxyz")
cache = IFCCache(model, max_fraction=0.5)
anchor = cache.calculate(atoms)
edited = atoms.copy()
edited.positions[0, 0] += 0.03
print(cache.plan(edited)["reuse"])
result = mosaic.calculate(edited, cache)
print(cache.last, cache.storage())
```

The first eligible call builds a partition. Set `rolling=True` to
commit each successful patch. Otherwise each edit starts from the
original anchor. For insertion, deletion or reorder, pass stable unique
nonnegative int64 identifiers to `cache.calculate(atoms, ids=...)` and
`cache.plan` at every endpoint. The default identifies atoms by row.
`cache.inspect` reports the affected set without computing a derivative.

To reuse an existing table, call
`IFCCache.from_ifcs(model, fc, ids=ids, aggregate=False)`.
The default rebuilds the anchor with the original engine, compares
metadata, energy, forces, ordered labels and blocks, and retains the
fresh data. Include this cost in break-even estimates. Only use
`trusted=True` for an exact, unedited, locally controlled full native
v0.6.1-engine result from the same frozen backend. A matching digest
cannot establish the correctness of an IFC table. Accelerated anchors
require verification. This option has no effect on checkpoint loading.
Attached anchors are fixed. A lazy attachment caches individual old
roots. Experimental `aggregate=True` retains the last old root group
and differentiates the affected scalar sum at each endpoint.

The cache follows the loaded depth and fitted cutoffs. For density MACE,
the first derivative payload includes the actual first product width and
one pair-energy channel. Every edit checks the backend binding and hashes
the live tensor contents to catch writes that bypass PyTorch version
counters. Start a fresh cache after fitting or reloading a model.

The default derivative budget is 512 MiB. It applies to retained or
active derivative payloads and excludes full output arrays, model,
graph and transient work. The current envelope permits nonempty
receivers of degree at most 12 and at most 128 lifted slots per root.
Aggregate masks additionally require symmetric adjacency and a raw grid
up to 256 MiB. Use `budget_bytes`, `max_fraction` and `strict=True`
to control admission. A large edit, missing identities after a size
change, changed cell, unsupported model or exceeded budget ordinarily
uses a full build while preserving the anchor. Strict mode raises
`mosaic.incremental.Unsupported` instead. Invalid input and a failed
derivative always raise. Caches are in-memory objects with no archive
extension. Keep the resulting IFCs for long-term storage.

See [derivations](DERIVATIONS.md) and the [measured tradeoffs](PERFORMANCE.md).
