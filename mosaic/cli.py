"""Build image-resolved force constants (IFCs) and calculate phonons from saved tables."""

import argparse
import json
import sys
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from . import (
    BACKENDS,
    IFCs,
    __version__,
    _bands_cli,
    _cli_json,
    _model_cli,
    calculate,
    convert_model,
    device_info,
    execution_summary,
    identify,
    load_backend,
    mesh,
    models,
    path,
    plan,
    validate,
)
from ._registry import ACCELERATION, ADAPTERS, ENGINES, OPTION_OWNER
from .backends import _plan_backend
from .checkpoints import _CheckpointError
from .ifc import _as_crystal
from .phonons import _cpu_execution, _options, evaluate


def _species_map(text):
    data = json.loads(text)
    if not isinstance(data, dict) or not data or not all(isinstance(t, str) for t in data.values()):
        raise argparse.ArgumentTypeError("expected a JSON map from chemical symbols to model types")
    return data


def _summary_option(sub):
    sub.add_argument("--summary", action="store_true", help="compact text report (default JSON)")


def _parser(parser_class=argparse.ArgumentParser):
    parser = parser_class(
        prog="mosaic",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Interactive terminal
  mosaic tui --example
  mosaic tui fc.npz
  mosaic tui mosaic-results/demo.svg

Phonons from the included example
  mosaic example demo.npz
  mosaic phonons demo.npz --q 0 .375 .3125
  mosaic phonons demo.npz --mesh 8 8 8 -o mesh.csv
  mosaic bands demo.npz --path auto -o bands.csv --plot bands.pdf

With your own model
  mosaic setup ~/models
  mosaic models list
  mosaic plan CELL --model mace-omat-0-medium --summary
  mosaic identify MODEL
  mosaic backends
  mosaic devices
  mosaic plan CELL --checkpoint MODEL --trust-checkpoint --device auto --summary
  mosaic build CELL new.npz --checkpoint MODEL --trust-checkpoint --device auto

Use 'mosaic COMMAND --help' for examples and options.""",
    )
    parser.add_argument("--version", action="version", version=__version__)
    cmds = parser.add_subparsers(dest="cmd", required=True, metavar="COMMAND", title="commands")
    cmds.add_parser("tui", help="open the interactive terminal in this environment")
    sub = cmds.add_parser("example", help="copy a small La₂IrPt IFC archive for offline use")
    sub.add_argument("output", type=Path, help="new .npz file, e.g. demo.npz")
    sub = cmds.add_parser(
        "phonons",
        help="write fractional q and signed frequencies in THz as CSV",
        allow_abbrev=False,
        description="Read a MOSAIC IFC archive with NumPy. Negative values denote imaginary modes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples
  mosaic phonons demo.npz --q 0 .375 .3125
  mosaic phonons demo.npz --q 0 0 0 --q .5 0 0 --intervals 40 -o path.csv
  mosaic phonons demo.npz --mesh 8 8 8 -o mesh.csv""",
    )
    sub.add_argument("ifc", help="saved IFC .npz")
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--q",
        type=float,
        nargs=3,
        metavar=("QX", "QY", "QZ"),
        action="append",
        help="fractional q, repeat for a path",
    )
    which.add_argument("--file", type=Path, help="whitespace-separated fractional q triples")
    which.add_argument(
        "--mesh",
        type=int,
        nargs=3,
        metavar=("NX", "NY", "NZ"),
        help="Gamma-centered grid dimensions",
    )
    sub.add_argument("--intervals", type=int, help="interpolate each segment with this many steps")
    _bands_cli.add_execution_options(sub)
    sub.add_argument("-o", "--output", type=Path, help="new CSV file, otherwise stdout")
    _bands_cli.add_parser(cmds)
    sub = cmds.add_parser("inspect", help="show IFC diagnostics and build provenance")
    sub.add_argument("ifc", help="saved IFC .npz")
    _summary_option(sub)
    cmds.add_parser("backends", help="list model families, install extras and package versions")
    devices = cmds.add_parser("devices", help="list visible CUDA devices and explain CPU fallback")
    _cli_json.json_option(devices)
    sub = cmds.add_parser(
        "identify",
        help="probe a local checkpoint without loading it",
        description="Read headers and SHA-256 only. A digest from this command cannot establish trust.",
    )
    sub.add_argument("checkpoint", type=Path)
    _model_cli.register(cmds)
    for name, msg, example in (
        ("describe", "inspect the architecture of a trusted model", ""),
        ("plan", "preview engine, device, acceleration and support size", "CELL"),
        ("build", "build FP64 IFCs from one periodic structure", "CELL new.npz"),
        ("validate", "compare each image against the original total energy", "CELL --plan-only"),
        ("convert-model", "export a trusted native model as a portable FP64 program", "new.pt"),
    ):
        usage = " ".join(
            p for p in ("%(prog)s", example.removesuffix(" --plan-only"), "[options]") if p
        )
        sub = cmds.add_parser(
            name,
            help=msg,
            allow_abbrev=name not in ("plan", "build"),
            usage=usage,
            description=msg[0].upper() + msg[1:] + ".",
            epilog=f"  mosaic {name} {example} --checkpoint MODEL --trust-checkpoint"
            + ("\nWithout a model, plan can only estimate TACE support." if name == "plan" else ""),
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        model = sub.add_argument_group("model and authorization")
        selector = model.add_mutually_exclusive_group()
        if name != "convert-model":
            selector.add_argument(
                "--model", action=_model_cli.Selector, help="ID from mosaic models list"
            )
            model.add_argument("--model-dir", type=Path, help="library for --model")
        selector.add_argument(
            "--checkpoint",
            action=_model_cli.Selector,
            type=Path,
            help="model file or directory, overrides checkpoint environment variables",
        )
        model.add_argument(
            "--backend", choices=("auto", *BACKENDS), help="family (default detect from contents)"
        )
        model.add_argument("--sha256", help="SHA-256 from an independently trusted source")
        model.add_argument(
            "--trust-checkpoint",
            action="store_true",
            default=None,
            help="authorize a trusted file without a pin (can execute code). TACE requires --sha256",
        )
        if name in ("plan", "build", "validate"):
            _summary_option(sub)
            model.add_argument(
                "--device", help="cpu (default), auto (prefer CUDA), cuda or cuda:INDEX"
            )
            sub.add_argument(
                "structure",
                type=Path,
                help="one ASE-readable periodic frame"
                + (" or a saved IFC .npz" if name == "validate" else ""),
            )
        if name == "build":
            sub.add_argument("output", type=Path, help="new IFC .npz")
        if name == "convert-model":
            sub.add_argument("output", type=Path, help="new portable TorchScript model")
            sub.add_argument("--check", type=Path, help="also validate IFCs on one small crystal")
        if name == "validate":
            sub.add_argument("--method", choices=("auto", "direct", "skew"), default="auto")
            sub.add_argument(
                "--repeats",
                type=int,
                nargs=3,
                metavar=("NX", "NY", "NZ"),
                help="direct supercell, must resolve every image",
            )
            sub.add_argument(
                "--plan-only", action="store_true", help="estimate reference size first"
            )
            sub.add_argument("--save", type=Path, help="write a new IFC archive only on success")
        selection = sub.add_argument_group("model-specific selections")
        selection.add_argument(
            "--head", help="MACE energy head (see 'mosaic models info ID' for saved names)"
        )
        selection.add_argument("--modal", help="SevenNet modality")
        selection.add_argument("--model-key", help="NequIP model key in a multi-model file")
        selection.add_argument(
            "--species-map", type=_species_map, help='NequIP map, e.g. {"Si":"type0","C":"type1"}'
        )
        if name in ("build", "plan"):
            _cli_json.json_option(sub)
            selection.add_argument(
                "--convention",
                choices=("native", "legacy"),
                help="TACE precision, native (default) or legacy (MOSAIC 0.1)",
            )
        weights = sub.add_argument_group("bare weights and graph programs")
        weights.add_argument("--config", type=Path, help="native JSON constructor config")
        weights.add_argument(
            "--spec", type=Path, help="JSON graph contract for a site-energy program"
        )
        weights.add_argument("--template", type=Path, help="native file defining the architecture")
        weights.add_argument("--template-sha256", help="authorize the template file separately")
        if name != "describe":
            compute = sub.add_argument_group("advanced execution controls")
            compute.add_argument(
                "--engine",
                choices=ENGINES,
                help="default auto, or projected for named MACE, NequIP and SevenNet "
                "with --acceleration off or --row-batch",
            )
        if name in ("plan", "build", "validate"):
            compute.add_argument(
                "--acceleration",
                choices=ACCELERATION,
                help="auto (default), off (disable acceleration planning), or require a route",
            )
            compute.add_argument("--workspace-bytes", type=int, help="CUDA planning limit in bytes")
            compute.add_argument(
                "--host-table-limit", type=int, help="host IFC byte limit for CUDA"
            )
            compute.add_argument("--tile", type=int, help="image rows per tile (default 256)")
            compute.add_argument(
                "--mace-fast",
                action="store_true",
                default=None,
                help="request the two-stage MACE product engine with projected fallback",
            )
            compute.add_argument(
                "--row-batch",
                type=int,
                help="fix derivative batch in sites, bypassing automatic acceleration",
            )
    sub = cmds.add_parser("convert", help="import a legacy run directory or compact IFC stencil")
    sub.add_argument("source", type=Path, help="full run directory or stencil.npz")
    sub.add_argument("output", type=Path)
    return parser


def _backends():
    def installed(package):
        try:
            return version(package)
        except PackageNotFoundError:
            return "missing"

    print(
        f"Python {sys.version.split()[0]} | torch {installed('torch')} | "
        f"ase {installed('ase')} | matscipy {installed('matscipy')}"
    )
    print(f"{'Backend':<12} {'Extra':<14} {'Package':<18} {'Version':<15} Selections")
    for name, adapter in ADAPTERS.items():
        extra = adapter.extra or name
        package = adapter.package or extra
        flags = " ".join("--" + k.replace("_", "-") for k in adapter.options)
        print(f"{name:<12} {extra:<14} {package:<18} {installed(package):<15} {flags}".rstrip())
    print("Allegro uses backend nequip with extra allegro. Add weights for safetensors.")
    print("Versions above are for this Python. Use 'mosaic env FAMILY' to check auto selection.")
    print("The prophet extra also requires the separate pinned prophet-mlip source (README).")
    print("Package versions alone cannot establish eligibility. Use 'mosaic plan --help'.")


def _phonons(a):
    if a.mesh and a.intervals is not None:
        raise ValueError("--intervals requires --q or --file")
    _options(a.device, a.batch, a.workspace_bytes, a.fourier)
    if a.mesh and a.device not in ("cpu", "auto"):
        raise ValueError("--mesh uses a CPU FFT. Select cpu or use --q or --file for CUDA.")
    q = mesh(a.mesh) if a.mesh else np.loadtxt(a.file, ndmin=2) if a.file else np.asarray(a.q)
    if a.intervals is not None:
        q = path(q, a.intervals)
    fc = _bands_cli.load_archive(a.ifc)
    if a.mesh:
        size = min(a.batch or 64, a.mesh[1] * a.mesh[2])
        freq = fc.mesh_frequencies(a.mesh, batch=size)
        reason = "mesh uses the CPU FFT" if a.device == "auto" else None
        execution = _cpu_execution(a.device, size, reason, fourier="numpy_fft")
    else:
        result = evaluate(fc, q, **_bands_cli.execution_options(a))
        freq, execution = result.frequencies, result.execution
    if a.output or not a.json:
        header = "qx,qy,qz," + ",".join(f"nu_{i + 1}_THz" for i in range(freq.shape[1]))
        with ExitStack() as cleanup, ExitStack() as streams:
            stream = sys.stdout
            if a.output:
                stream = streams.enter_context(a.output.open("x"))
                cleanup.callback(a.output.unlink, missing_ok=True)
            np.savetxt(
                stream,
                np.column_stack((q, freq)),
                delimiter=",",
                header=header,
                comments="",
                fmt="%.17g",
            )
            streams.close()
            cleanup.pop_all()
    if a.json:
        return {
            "ifc": a.ifc,
            "csv": str(a.output) if a.output else None,
            "points": len(freq),
            "modes": freq.shape[1],
            "frequency_min": float(freq.min()),
            "frequency_max": float(freq.max()),
            "units": {"q": "fractional (IFC reciprocal basis)", "frequency": "THz"},
            "execution": execution,
        }


def _model_options(a):
    options = {}
    if getattr(a, "model", None) is not None:
        if not hasattr(a, "entry"):
            a.entry = models.resolve(a.model, model_dir=a.model_dir)
        a.checkpoint = a.entry._checkpoint(a.backend)
    elif getattr(a, "model_dir", None) is not None:
        raise ValueError("--model-dir requires --model ID. Use --checkpoint for a direct path.")
    if a.backend is None:
        # Keep the original weight-free TACE planning shortcut.
        a.backend = _plan_backend() if a.cmd == "plan" and a.checkpoint is None else "auto"
    if a.spec is not None:
        options["spec"] = json.loads(a.spec.read_text())
    for key, name in OPTION_OWNER.items():
        if key == "spec":
            continue
        if getattr(a, key, None) is not None:
            if a.backend not in ("auto", name):
                raise ValueError(f"--{key.replace('_', '-')} requires --backend {name}")
            options[key] = getattr(a, key)
    for key in ("sha256", "trust_checkpoint"):
        if getattr(a, key) is not None:
            if a.backend == "tace" and key == "trust_checkpoint":
                raise _CheckpointError(
                    "authorization_required",
                    "TACE requires a trusted SHA-256. Supply --sha256 instead.",
                )
            options[key] = getattr(a, key)
    if a.template is None and a.template_sha256:
        raise ValueError("--template-sha256 requires --template")
    if a.template is not None:
        if a.config is not None:
            raise ValueError("choose either --config or --template")
        selection = {
            k: v for k, v in options.items() if k in ("head", "modal", "model_key", "species_map")
        }
        try:
            options["template"] = load_backend(
                a.backend, a.template, sha256=a.template_sha256, **selection
            ).model
        except _CheckpointError as exc:
            if exc.code in ("authorization_required", "digest_mismatch"):
                problem = (
                    "unknown checkpoint SHA-256"
                    if exc.code == "authorization_required"
                    else "SHA-256 mismatch"
                )
                raise _CheckpointError(
                    exc.code,
                    f"Template has an {problem}. Verify the template file and supply "
                    "its independently trusted --template-sha256.",
                ) from exc
            raise
    for key in (
        "checkpoint",
        "device",
        "tile",
        "row_batch",
        "engine",
        "config",
        "acceleration",
        "workspace_bytes",
        "host_table_limit",
    ):
        if getattr(a, key, None) is not None:
            options[key] = getattr(a, key)
    return options


def _report(data, summary):
    if not summary:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print(execution_summary(data.get("metadata", data)))
    if "atoms" in data:
        print(
            f"{data['atoms']} atoms | {data['translations']} translations | "
            f"ASR {data['asr_eV_A2']:.3g} eV/Å² | reciprocity {data['reciprocity_eV_A2']:.3g} eV/Å²"
        )
        if data["fmax_eV_A"] is not None:
            print(f"Maximum force {data['fmax_eV_A']:.4g} eV/Å")
    if "output_bytes" in data:
        print(
            f"{data['n']} atoms | {data['edges']} edges | "
            f"padded IFC table {data['output_bytes']:,} bytes (excludes working memory)"
        )
    if "reference_atoms" in data:
        print(
            f"Reference cells {data['native_supercells']} | atoms per cell {data['reference_atoms']}"
        )
    if data.get("passed"):
        print(
            f"Validation passed | maximum block error {data['max_abs']['image_blocks_eV_A2']:.3g} eV/Å²"
        )


def _run(a):
    output = getattr(a, "output", None) or getattr(a, "save", None)
    if output and output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if a.cmd == "backends":
        return _backends()
    if a.cmd == "devices":
        info = device_info()
        if a.json:
            return info
        print(f"Python    {info['python']}")
        if info["torch_version"]:
            print(
                f"PyTorch   {info['torch_version']}   CUDA {info['cuda_version'] or 'unavailable'}"
            )
        print("cpu       CPU")
        for row in info["cuda"]:
            print(f"{row['device']:<10}{row['name']}")
        print(f"Preferred device   {info['default']}")
        if info["reason"]:
            print(info["reason"])
        return
    if a.cmd == "setup":
        from ._settings import setup

        return setup(a)
    if a.cmd == "env":
        from ._environments import environment

        return environment(a)
    if a.cmd == "models":
        return _model_cli.inventory(a)
    if a.cmd == "example":
        sample = files("mosaic").joinpath("data", "la.mace.ifc.npz").read_bytes()
        with a.output.open("xb") as stream:
            stream.write(sample)
        print(f"Wrote La₂IrPt IFCs to {a.output}")
        return
    if a.cmd == "identify":
        return _report(identify(a.checkpoint), False)
    if a.cmd == "phonons":
        return _phonons(a)
    if a.cmd == "bands":
        return _bands_cli.run(a)
    if a.cmd == "inspect":
        fc = IFCs.load(a.ifc)
    elif a.cmd == "convert":
        from .archive import from_stencil, from_worker20

        fc = from_worker20(a.source) if a.source.is_dir() else from_stencil(a.source)
    else:
        options = _model_options(a)
        if a.cmd == "convert-model":
            model = load_backend(a.backend, **options)
            return _report(
                convert_model(model, a.output, check=_as_crystal(a.check) if a.check else None),
                False,
            )
        if a.cmd == "describe":
            description = load_backend(a.backend, **options).describe()
            if a.model is not None:
                description["model_id"] = a.entry.model_id
            return _report(description, False)
        if a.cmd == "plan":
            if (a.json or a.model is not None) and not (a.backend == "tace" and not options):
                c = _as_crystal(a.structure)
                forecast = models.plan(c, load_backend(a.backend, **options))
            else:
                forecast = plan(a.structure, a.backend, **options)
            if a.json:
                return _model_cli.report(a, forecast)
            if a.model is not None:
                _model_cli.show_selection(a, forecast)
            return _report(forecast, a.summary)
        if a.cmd == "validate":
            report = validate(
                a.structure,
                a.backend,
                method=a.method,
                repeats=a.repeats,
                plan_only=a.plan_only,
                save=a.save,
                **options,
            )
            return _report(report, a.summary)
        c = _as_crystal(a.structure)
        start = perf_counter()
        model = load_backend(a.backend, **options)
        model_ready = perf_counter()
        fc = calculate(c, model)
        if a.model is not None:
            fc.metadata["model_id"] = a.entry.model_id
            _model_cli.show_selection(a, fc)
        print(
            f"Model load {model_ready - start:.3f} s, IFC construction "
            f"{perf_counter() - model_ready:.3f} s",
            file=sys.stderr,
        )
    if output:
        fc.save(output)
    if a.cmd == "build" and a.json:
        return _model_cli.report(a, fc)
    _report(dict(**fc.diagnostics(), metadata=fc.metadata), getattr(a, "summary", False))


def main(argv=None):
    standalone = argv is None
    argv = sys.argv[1:] if standalone else list(argv)

    def prepare(args):
        if standalone and args.cmd in ("plan", "build", "describe", "validate", "convert-model"):
            from ._environments import route

            route(args, argv)

    if argv[:1] == ["tui"]:
        # The native CLI owns its flags, help and positional file argument.
        from ._tui import main as launch_tui

        return launch_tui(argv[1:])
    options = argv[: argv.index("--")] if "--" in argv else argv
    if (
        options
        and options[0] in ("devices", "models", "plan", "build", "bands", "phonons", "setup", "env")
        and any(arg == "--json" or arg.startswith("--json=") for arg in options)
    ):
        domain = _bands_cli if argv[0] in ("bands", "phonons") else _model_cli
        return _cli_json.respond(argv, _parser(_cli_json.JsonParser), _run, domain._error, prepare)
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        prepare(args)
        _run(args)
    except FileExistsError as exc:
        parser.error(f"{exc}. Choose a new output path.")
    except FileNotFoundError as exc:
        parser.error(f"{str(exc).rstrip('.')}. Check input paths and the output directory.")
    except MemoryError as exc:
        parser.error(
            f"{exc or 'insufficient memory'}. Check 'mosaic plan' and the requested memory limits."
        )
    except (BadZipFile, EOFError) as exc:
        parser.error(f"Invalid or incomplete archive ({exc}). Check the file and its source.")
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ImportError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        parser.error(
            f"{exc}. See 'mosaic {args.cmd} --help'." if not str(exc).endswith(".") else str(exc)
        )
