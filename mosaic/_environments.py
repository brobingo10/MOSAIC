"""Choose a model runtime on demand. Never look for programs in a model library."""

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import _settings, models
from ._registry import ADAPTERS

_PROPHET = (
    "prophet-mlip @ https://github.com/kairosmaterial/prophet/archive/"
    "dcfdc0b143978652d573630f1d2a6ce09e0c610a.tar.gz"
    "#sha256=79296d5670bcdd23997cdefaa4b806fd571f2210ea2558c5d0acdcd28b30dfca"
)

# Only run this inside a user-designated or MOSAIC-created environment.
# Importing torch here can take seconds and initialize a device.
_PROBE = """
import importlib.metadata as md, json, sys
if sys.version_info < (3, 11):
    sys.exit(1)
packages = {}
for name in sys.argv[1:]:
    try:
        packages[name] = md.version(name)
    except md.PackageNotFoundError:
        packages[name] = None
print(json.dumps(packages))
"""


def _python(folder):
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _candidates(roots, managed):
    for root in map(Path, roots):
        if _python(root).is_file():
            yield _python(root), "registered"
        elif root.is_dir():
            # One level only. Don't follow links into unregistered folders.
            for item in sorted(root.iterdir()):
                if not item.is_symlink() and (item / "pyvenv.cfg").is_file():
                    yield _python(item), "registered"
    # Prefer the exact profile, then reuse compatible environments. For
    # example, an Allegro environment can also run a NequIP model.
    suffix = managed.name.rsplit("-", 1)[-1]
    others = sorted(managed.parent.glob(f"*-{suffix}"))
    for profile in dict.fromkeys([managed, *others]):
        if profile.is_symlink():
            continue
        for item in sorted(profile.glob("env-*")):
            if not item.is_symlink() and (item / ".ready").is_file():
                yield _python(item), "managed"


def _probe(python, names):
    try:
        reply = subprocess.run(
            [str(python), "-I", "-B", "-c", _PROBE, *names],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=8,
            check=True,
        )
        versions = json.loads(reply.stdout)
        if (
            isinstance(versions, dict)
            and set(versions) == set(names)
            and all(v is None or isinstance(v, str) for v in versions.values())
        ):
            return versions
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {}


def _requirements(extras):
    """Use the constraints shipped with this MOSAIC installation, including in a checkout."""
    from importlib.metadata import requires

    from packaging.requirements import Requirement

    source = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if source.is_file() and (source.parent / "tui/Cargo.toml").is_file():
        import tomllib

        project = tomllib.loads(source.read_text(encoding="utf-8"))["project"]
        items = list(project["dependencies"])
        for name in extras:
            items.extend(project["optional-dependencies"][name])
    else:
        items = requires("mosaic-ifc") or []
    result = []
    for item in items:
        req = Requirement(item)
        if req.marker is None or any(req.marker.evaluate({"extra": e}) for e in extras):
            req.marker = None
            result.append(req)
    return result


def _torch_choice(choice):
    if choice != "auto":
        return choice
    if sys.platform == "linux" and platform.machine() == "x86_64":
        return "cu128" if Path("/dev/nvidiactl").exists() else "cpu"
    return "default"


def _create(managed, extras, torch, names):
    import venv

    requirements = _requirements(extras)
    managed.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="env-", dir=managed))
    python = _python(folder)
    try:
        print(f"Setting up {extras[0]} in {folder}", file=sys.stderr, flush=True)
        venv.EnvBuilder(with_pip=True).create(folder)
        pip = [str(python), "-I", "-m", "pip", "--disable-pip-version-check", "--no-input"]

        # Keep parent pip target settings out of the isolated install.
        env = os.environ.copy()
        for key in ("PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER", "PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        env.update(PIP_CONFIG_FILE=os.devnull, VIRTUAL_ENV=str(folder))

        def run(*args):
            subprocess.run(
                [*pip, *args], check=True, stdout=sys.stderr, stdin=subprocess.DEVNULL, env=env
            )

        if torch != "default":
            stack = [
                str(r) for r in requirements if r.name in ("torch", "torchvision", "torchaudio")
            ]
            run(
                "install",
                "--no-compile",
                "--index-url",
                f"https://download.pytorch.org/whl/{torch}",
                *stack,
            )
        packages = list(map(str, requirements))
        if "prophet" in extras:
            packages.append(_PROPHET)
        run("install", "--no-compile", *packages)
        run("check")
        versions = _probe(python, names)
        if not versions or not all(versions.values()):
            raise RuntimeError("The new environment is missing required packages.")
        (folder / ".ready").touch()
        return python, versions
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Environment setup failed. Check the pip log and available space."
        ) from exc
    finally:
        if not (folder / ".ready").is_file():
            shutil.rmtree(folder, ignore_errors=True)


def choose(family, *, weights=False, create=False):
    """Check package metadata only. Downloads require a separate explicit create request."""
    if family not in (*ADAPTERS, "allegro"):
        raise ValueError("Choose a recognized model or a family from mosaic backends.")
    base = "nequip" if family == "allegro" else family
    info = models._runtime(
        base, "safetensors" if weights else "", models._package_version, allegro=family == "allegro"
    )
    extras = info["extras"]
    versions = info["packages"]
    versions["numpy"] = models._package_version("numpy")
    settings = _settings.read()
    torch = _torch_choice(settings.get("torch", "auto"))
    managed = _settings.data_dir() / "envs" / ("-".join(extras) + "-" + torch)
    result = {
        "family": family,
        "label": "Allegro" if family == "allegro" else ADAPTERS[base].class_name,
        "extras": extras,
        "torch": torch,
        "python": None,
        "source": "missing",
        "driver": str(Path(__file__).resolve().with_name("_env_main.py")),
    }

    def found(python, source, packages):
        return dict(result, python=str(python), source=source, packages=packages)

    # Reuse the adapters' actual load requirements. A different PyTorch,
    # ASE or NumPy version need not prevent a working installation being used.
    checked = {"mace-torch", "nequip", "chgnet", "mattersim", "tace", "sevenn"}
    if base in ("mace", "nequip", "tace", "tece", "prophet"):
        checked.add("e3nn")
    required = {r.name: r.specifier for r in _requirements(extras) if r.name in checked}

    def usable(packages):
        if not packages or not all(packages.values()):
            return False
        if base == "prophet" and packages["prophet-mlip"] != "0.1.0":
            return False
        return all(packages[name] in spec for name, spec in required.items())

    if usable(versions):
        return found(sys.executable, "current", versions)
    for python, source in _candidates(settings.get("env_roots", []), managed):
        if python == Path(sys.executable) or not python.is_file():
            continue
        packages = _probe(python, versions)
        if usable(packages):
            return found(python, source, packages)
    if create:
        python, packages = _create(managed, extras, torch, versions)
        return found(python, "managed", packages)
    return result


def environment(args):
    family = args.name
    weights = args.weights
    if family not in (*ADAPTERS, "allegro"):
        entry = models.resolve(args.name, model_dir=args.model_dir)
        if not entry.extras or not entry.family:
            raise ValueError(entry.reason or "Unable to identify the model family.")
        family = "allegro" if "allegro" in entry.extras else entry.family
        weights |= "weights" in entry.extras
    result = choose(family, weights=weights, create=args.create)
    if args.json:
        return result
    if result["python"]:
        print(f"{family}  {result['python']} ({result['source']})")
    else:
        print(f"No environment found. Run mosaic env {args.name} --create to set one up.")


def route(args, argv):
    """Only command-line entry points may replace the process. Never replace an API caller."""
    if os.environ.get("MOSAIC_ENV") == "current" or not hasattr(args, "backend"):
        return
    output = getattr(args, "output", None) or getattr(args, "save", None)
    if output and output.exists():
        return
    interactive = sys.stdin.isatty() and sys.stderr.isatty() and not getattr(args, "json", False)
    if getattr(args, "model", None):
        entry = args.entry = models.resolve(args.model, model_dir=args.model_dir)
        entry._checkpoint(args.backend)
        family, fmt = entry.family, entry.format
        digest, known = entry.sha256, entry.authorization == "catalogued"
        allegro = "allegro" in entry.extras
        if entry.architecture == "unsupported":
            return
    elif args.checkpoint and not getattr(args, "model_dir", None):
        if not interactive and not (
            _settings.read().get("env_roots") or (_settings.data_dir() / "envs").is_dir()
        ):
            return
        from .checkpoints import identify

        info = identify(args.checkpoint)
        family, fmt = info["backend"], info["format"]
        if info.get("architecture") == "unsupported" or (
            family and args.backend not in (None, "auto", family)
        ):
            return
        digest, known = info["sha256"], bool(info["known_model"])
        allegro = info.get("metadata", {}).get("allegro")
    else:
        return
    if not family and args.backend in ADAPTERS:
        family = args.backend
    if not family or (args.sha256 and args.sha256.lower() != digest):
        return
    if not (known or args.sha256 or (args.trust_checkpoint and family != "tace")):
        return
    profile = "allegro" if allegro else family
    weights = fmt.startswith("safetensors")
    result = choose(profile, weights=weights)
    if not result["python"] and interactive:
        print(
            f"Set up a separate {profile} environment? Packages may be large. [y/N] ",
            end="",
            file=sys.stderr,
            flush=True,
        )
        if sys.stdin.readline().strip().lower() not in ("y", "yes"):
            raise ValueError("Setup cancelled. No model was loaded.")
        result = choose(profile, weights=weights, create=True)
    if not result["python"]:
        extra = " --weights" if weights else ""
        print(f"To set up this model, run mosaic env {profile} --create{extra}", file=sys.stderr)
    elif result["source"] != "current":
        python = result["python"]
        if interactive:
            print(f"Using {profile} in {python}", file=sys.stderr, flush=True)
        os.execv(python, [python, "-I", "-B", result["driver"], *argv])
