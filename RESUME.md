# Research handoff at the v0.6.0 freeze

The source baseline is [v0.5.1](https://github.com/brobingo10/MOSAIC/tree/v0.5.1), commit `24d3ba7971293f9e1da7fccd83572f27889ea197`. The [compatibility guide](COMPATIBILITY.md) defines supported inputs. [Measurements](PERFORMANCE.md) and the [reproduction guide](validation/README.md#v060-compatibility-study) identify the completed studies. This document records the work still open when feature development stopped.

## Evidence at the cutoff

- The original 37 reference sets and 21 added cases cover 52 distinct image-resolved calculations. Five alternate projection checks and one folded-only control explain the difference. The 220,943-block total counts each resolved geometry and model selection once.
- The archived automatic and portable matrices used generic affine transport. The final [linear actions](mosaic/_linear.py) were checked separately against the saved tables for all 50 affected combinations of device, model, selection, structure and native or portable execution. See `edge_regression` in [checks.json](validation/results/compatibility/checks.json). These comparisons reuse the independent periodic controls.
- The paired CPU edge timings and the four extra CUDA dense Si medians predate that change. All other paired results used unaffected paths. There is no complete final timing series for the optimized edge path or for every added adapter. [The paired driver](validation/benchmark_compatibility.py) and [the extension driver](validation/benchmark_extensions.py) retain the measurement procedure.

## Preliminary observations

These are individual development profiles on the same host. They do not have the trial counts, rotated ordering or isolation of the paired study. Keep them separate from release speed ratios.

| Dense Si calculation | Generic edge transport | Trial with sender reuse |
|---|---:|---:|
| NequIP-OAM-L, one CPU thread | 186.40 s | 54.93 s |
| NequIP-OAM-L, CUDA | 3.90 s | 2.17 s |
| SevenNet-0, one CPU thread | 14.92 s | 5.13 s |

The sender action reuses geometry-dependent filters and linear input maps across periodic images. It must exclude constant terms such as the fixed SevenNet modality. Preserve the full preactivation for bond curvature and mixed derivatives. The deterministic direction check provides a diagnostic. Correctness for a new step still depends on its affine decomposition.

For TECE and Prophet, restricting receiver output to the required prefix avoided work on sender-only slots. Exploratory grouped Cu chain builds took 8.28 s and 13.45 s respectively on CPU. A second GPU build took 0.91 s and 1.40 s. These were individual runs. No comparison with v0.5.1 exists for these adapters. Large saved activations, hardware-dependent batching and the cost of reverse propagation remain open issues.

## Unfinished compatibility work

**Unpinned e3nnTACE.** Only the exact TACE-OAM-L digest uses the dedicated kernel. The local SO(2) TECE path uses the separate receiver implementation in [tece.py](mosaic/tece.py). Its embedding and receiver bodies also serve TACE-OAM-L export. Reusing them for arbitrary convolution-only TACE training configurations was left at the design stage. A separate tentative `e3nn_tace` discriminator was removed from the release before any native qualification. The older normalization, edge updates, wrapper defaults, fidelity and energy-readout conventions need independent checks. Keep the original TACE pin and precision conventions intact.

**Portability.** Native-to-portable verification covers the saved programs and operator layouts listed in the guide. Trace capture for TACE, TECE and Prophet uses PyTorch 2.10.0 internals. Complete reconstruction of frozen inference programs with missing buffers or metadata remains unresolved. TorchScript class names, acceleration flags and scripted backward behavior can vary across upstream releases.

**Engine choice.** The current estimates use support size, degree, parameter count and the available algebra. Peak allocation can grow sharply on translated graphs. For example, SevenNet-0 on La₂IrPt allocated about 2.18 GiB of extra CUDA tensors on the graph path. The portable TACE program also took substantially longer on CPU than the pinned native kernel. No universal cost or memory guarantee was established.
