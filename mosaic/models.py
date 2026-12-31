"""Offline checkpoint inventory and selection. No model imports during inspection."""

import hashlib
import os
import re
import stat
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

from . import _bundle, _settings, checkpoints
from ._registry import ADAPTERS
from .backends import _optimization, load_backend
from .backends import plan as _plan
from .ifc import IFCs


def model_directory(model_dir=None) -> Path:
    """Return the effective absolute path, without creating or modifying it."""
    if model_dir is None:
        model_dir = os.environ.get("MOSAIC_MODEL_DIR")
        if not model_dir:
            model_dir = _settings.read().get("model_dir") or _settings.data_dir() / "models"
    return Path(model_dir).expanduser().absolute()


class SelectionError(ValueError):
    """An unsuccessful inventory lookup, including an ambiguous selector."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, kw_only=True)
class ModelEntry:
    """One content identity with all equivalent locations in deterministic order."""

    model_id: str
    display_name: str
    paths: tuple[Path, ...]
    recognition: str
    reason: str | None = None
    family: str | None = None
    format: str | None = None
    architecture: str | None = None
    metadata: dict = field(default_factory=dict)
    sha256: str | None = None
    sha256_kind: str | None = None
    candidates: tuple[str, ...] = ()
    authorization: str = "unchecked"
    runtime: str = "unchecked"
    packages: dict[str, str | None] = field(default_factory=dict)
    missing_dependencies: tuple[str, ...] = ()
    extras: tuple[str, ...] = ()
    selection_flags: tuple[str, ...] = ()
    members: tuple[str, ...] = ()

    def as_dict(self):
        """JSON-compatible discovery record. A scan cannot establish eligibility."""
        record = asdict(self)
        record["paths"] = [str(p) for p in self.paths]
        return dict(record, eligibility="unchecked", planned_engine=None, actual_engine=None)

    def _checkpoint(self, backend=None):
        if not self.sha256:
            raise SelectionError("unreadable_model", f"{self.paths[0]}: {self.reason}")
        if self.candidates and backend not in (None, "auto", *self.candidates):
            raise SelectionError(
                "backend_mismatch",
                f"{self.model_id} appears to be {', '.join(self.candidates)}, not {backend}. "
                "Check the selection or omit --backend.",
            )
        return checkpoints._Selection(self.paths[0], self.sha256)

    def load(self, **options):
        """Load a reusable backend, preserving load_backend's trust and selection rules."""
        if "checkpoint" in options or "model" in options:
            raise ValueError(
                "select one library entry or pass checkpoint= or model= to load_backend"
            )
        return load_backend(checkpoint=self._checkpoint(options.get("backend")), **options)


def _model_id(family, digest):
    known = checkpoints._PINS.get(family, {}).get(digest)
    if known:
        return re.sub("[^a-z0-9]+", "-", known.lower()).strip("-")
    return "sha256:" + digest


def _package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _runtime(family, fmt, installed, *, allegro=False):
    if not family:
        return {}
    adapter = ADAPTERS[family]
    extras = [adapter.extra or family]
    names = {"torch", "ase", "matscipy", adapter.package or extras[0]}
    if allegro and family == "nequip":
        names.add("nequip-allegro")
        extras[0] = "allegro"
    if family in ("mace", "nequip", "sevennet", "tace", "tece", "prophet"):
        names.add("e3nn")
    if family in ("sevennet", "mattersim", "tace", "tece", "prophet"):
        names.add("torch-geometric")
    if family == "mattersim":
        names.add("torch-runstats")
    if fmt.startswith("safetensors"):
        names.add("safetensors")
        extras.append("weights")
    packages = {k: installed(k) for k in sorted(names)}
    missing = tuple(k for k, v in packages.items() if v is None)
    flags = tuple("--" + k.replace("_", "-") for k in adapter.options)
    return {
        "runtime": "missing" if missing else "installed",
        "packages": packages,
        "missing_dependencies": missing,
        "extras": tuple(extras),
        "selection_flags": flags,
    }


def _recognition(info):
    if info["known_model"]:
        return "catalogued", None
    if len(info["candidates"]) > 1:
        return "ambiguous", "Choose --backend from " + ", ".join(info["candidates"])
    fmt = info["format"]
    if info.get("architecture") == "unsupported":
        return "recognized", info["reason"]
    if info.get("architecture") == "required":
        return "weights", info["reason"]
    if fmt == "aotinductor":
        return "unrecognized", "Compiled artifact. Supply a differentiable source model."
    if fmt in ("torch-state", "safetensors") or info.get("sha256_kind") == "bundle":
        if info.get("architecture") == "embedded" and info["backend"]:
            return "weights", None
        reason = "Weights. Supply --config or --template if the architecture is absent."
        if not info["backend"]:
            reason += " Specify --backend."
        return "weights", reason
    if not info["backend"]:
        return "unrecognized", info.get("reason") or f"No unique family signature in {fmt} input."
    return "recognized", None


def _entry(path, info, installed):
    family, fmt, digest = info["backend"], info["format"], info["sha256"]
    recognition, reason = _recognition(info)
    auth = "sha256_required" if family == "tace" else "required"
    runtime = {}
    if info.get("architecture") != "unsupported":
        runtime = _runtime(family, fmt, installed, allegro=info.get("metadata", {}).get("allegro"))
        if info.get("architecture") == "required":
            if not checkpoints._legacy_weights(info):
                runtime["selection_flags"] += ("--config",)
            runtime["selection_flags"] += ("--template", "--template-sha256")
    return ModelEntry(
        model_id=_model_id(family, digest),
        display_name=info["known_model"] or path.name,
        paths=(path,),
        family=family,
        format=fmt,
        architecture=info.get("architecture"),
        metadata=info.get("metadata", {}),
        sha256=digest,
        sha256_kind=info.get("sha256_kind", "file"),
        candidates=tuple(info["candidates"]),
        recognition=recognition,
        reason=reason,
        authorization="catalogued" if info["known_model"] else auth,
        members=tuple(sorted(info.get("members", ()))),
        **runtime,
    )


# Malformed metadata or an unreadable item should not hide other fits.
_PROBE_ERRORS = (OSError, ValueError, TypeError, RuntimeError, EOFError, BadZipFile, ZlibError)


def _unreadable(root, path, error):
    relative = os.fsencode(path.relative_to(root))
    return ModelEntry(
        model_id="unreadable:" + hashlib.sha256(relative).hexdigest(),
        display_name=path.name,
        paths=(path,),
        recognition="unreadable",
        reason=str(error) or type(error).__name__,
    )


def _partial_members(index):
    # Even an incomplete index can identify its remaining shards. Use only
    # names already in this directory. Never open a path from a broken index.
    try:
        table = _bundle.read_object(index).get("weight_map")
    except _PROBE_ERRORS:
        return set()
    if not isinstance(table, dict):
        return set()
    return {v for v in table.values() if isinstance(v, str)}


def _loose_files(root, folder, files, installed):
    # An arbitrary native checkpoint can also have a reserved bundle filename.
    # Only tensor containers are candidates for a single-file weight directory.
    single = False
    # Defer config.json until we know whether a tensor bundle owns it.
    for name in sorted(files, key=lambda name: name == "config.json"):
        if name == "config.json" and single:
            continue
        path = files[name]
        try:
            info = checkpoints._inspect_file(path)
            if name in _bundle._INDEX and info["format"] == "unknown":
                raise ValueError("invalid or incomplete weight index")
            if (
                name in _bundle._SINGLE
                and not info["known_model"]
                and info["format"]
                in ("torch-state", "torch-checkpoint", "safetensors", "nequip-legacy-state")
            ):
                single = True
            else:
                yield _entry(path, info, installed)
        except _PROBE_ERRORS as exc:
            yield _unreadable(root, path, exc)

    if single:
        try:
            bundle = _bundle.discover(folder)
            yield _entry(folder, bundle.inspect(), installed)
        except _PROBE_ERRORS as exc:
            yield _unreadable(root, folder, exc)


def _scan_folder(root, folder, installed):
    files, children = {}, []
    try:
        paths = sorted(folder.iterdir())
    except OSError as exc:
        if folder == root:
            raise
        yield _unreadable(root, folder, exc)
        return
    for path in paths:
        try:
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                children.append(path)
            elif stat.S_ISREG(mode):
                files[path.name] = path
            else:
                yield _unreadable(root, path, "Skipping symlink or non-regular file.")
        except OSError as exc:
            yield _unreadable(root, path, exc)

    # Discover indexes by *contents* before inspecting any standalone files.
    # A shard may sort ahead of the index, including a renamed one.
    consumed = set()
    for name, path in files.items():
        if name == "config.json":
            continue
        try:
            bundle = _bundle.discover(path)
            if bundle is None:
                continue
            consumed.update(bundle.members)
            yield _entry(path, bundle.inspect(), installed)
        except _PROBE_ERRORS as exc:
            consumed.add(name)
            members = _partial_members(path)
            if members or name in _bundle._INDEX:
                consumed.update(members)
                consumed.add("config.json")
            yield _unreadable(root, path, exc)

    loose = {name: path for name, path in files.items() if name not in consumed}
    yield from _loose_files(root, folder, loose, installed)
    for child in children:
        yield from _scan_folder(root, child, installed)


def discover(model_dir=None) -> tuple[ModelEntry, ...]:
    """Scan regular files and supported bundles recursively without executing them."""
    root = model_directory(model_dir)
    entries = {}
    for entry in _scan_folder(root, root, cache(_package_version)):
        key = entry.sha256 or entry.model_id
        if key in entries:
            other = entries[key]
            entry = replace(other, paths=other.paths + entry.paths)
        entries[key] = entry
    return tuple(sorted(entries.values(), key=lambda e: (e.model_id, e.paths)))


def resolve(model_id, *, model_dir=None) -> ModelEntry:
    """Select a catalog name or unique sha256: prefix without authorizing a load."""
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("supply a model ID from 'mosaic models list'")
    root = model_directory(model_dir)
    key = model_id.lower()
    entries = discover(root)
    if re.fullmatch(r"sha256:[0-9a-f]{8,64}", key):
        matches = [e for e in entries if e.sha256 and e.sha256.startswith(key[7:])]
    else:
        matches = [e for e in entries if e.model_id == key]
    if not matches:
        raise SelectionError(
            "model_not_found", f"No model {model_id!r} in {root}. Run 'mosaic models list'."
        )
    if len(matches) > 1:
        choices = ", ".join("sha256:" + e.sha256 for e in matches)
        raise SelectionError("ambiguous_model", f"Ambiguous model {model_id!r}. Choose {choices}.")
    return matches[0]


def load(model_id, *, model_dir=None, **options):
    """Resolve a library ID and load it once for mosaic.plan and mosaic.calculate."""
    return resolve(model_id, model_dir=model_dir).load(**options)


def plan(atoms, backend):
    """Run mosaic.plan with a loaded backend and include the resolved identity."""
    forecast = _plan(atoms, backend)
    # The dedicated TACE baseline can omit the architecture in its support plan.
    if "architecture" not in forecast:
        forecast["architecture"] = backend.describe()
    digest = forecast["architecture"]["sha256"]
    return dict(forecast, model_id=_model_id(backend.name, digest), sha256=digest)


def execution_report(result):
    """Summarize a real plan or completed IFCs without re-running planning."""
    built = isinstance(result, IFCs)
    info = result.metadata if built else result
    architecture = info if built else info.get("architecture", {})
    family = info.get("backend", "").removeprefix("mosaic.")
    digest = architecture.get("sha256")
    device = info.get("device")
    engine = info.get("engine")
    unchecked = not engine or info.get("acceleration_status") in (None, "unchecked")
    kind = None
    if device and engine and not unchecked:
        if engine.startswith("gpu-"):
            kind = "specialized_cuda"
        elif device.startswith("cuda"):
            kind = "ordinary_cuda"
        else:
            kind = "cpu"
    support = info.get("plan", {}) if built else info
    gpu = info.get("gpu", {}) if built else info
    memory = {key: value for key, value in support.items() if key.endswith("_bytes")}
    memory.update({key: value for key, value in gpu.items() if key.endswith("_bytes")})
    for key in ("split_workspace_bytes", "fused_work_bytes"):
        if key in info:
            memory[key] = info[key]
    if "fp64_hidden_peak" in support:
        memory["fp64_hidden_peak_bytes"] = support["fp64_hidden_peak"]
    if "phase_estimates" in gpu:
        memory["phase_estimates_bytes"] = gpu["phase_estimates"]
    variant = {
        key: architecture[key]
        for key in ("head", "modal", "model_key", "species_map", "convention")
        if key in architecture
    }
    report = {
        "model_id": _model_id(family, digest) if digest else None,
        "sha256": digest,
        "sha256_kind": architecture.get("sha256_kind"),
        "backend": info.get("backend"),
        "variant": variant,
        "device": device,
        "acceleration_requested": info.get("acceleration"),
        "engine_setting": info.get("engine_requested"),
        "eligibility": "unchecked" if unchecked else "eligible",
        "planned_engine": engine if not built and not unchecked else None,
        "actual_engine": engine if built else None,
        "execution_kind": kind,
        "row_engine": info.get("row_engine"),
        "subengine": info.get("subengine"),
        "release_engine": gpu.get("release_engine"),
        "engine_reason": info.get("engine_reason"),
        "acceleration_status": info.get("acceleration_status"),
        "acceleration_reason": info.get("acceleration_reason"),
        "fallback_reason": info.get("acceleration_fallback") or info.get("mace_fallback"),
        "mace_fallback": info.get("mace_fallback"),
        "memory": memory,
        "atoms": support.get("n"),
        "edges": support.get("edges"),
        "cutoff_gap_A_capped": info.get("cutoff_gap_A_capped"),
    }
    for key in ("cuda_route", "cuda_runtime", "optimization_reason", "optimization_declines"):
        if key in gpu:
            report[key] = gpu[key]
    if optimization := _optimization(info):
        report["optimization"] = optimization
        for key in (
            "cpu_threads",
            "native_threads",
            "reduced_polynomial",
            "symmetry_method",
            "signed_transform",
            "group",
            "orbit_sites",
            "orbit_edges",
            "edge_derivatives",
            "site_batch",
            "site_layers",
            "site_variant",
            "fused_scatter",
            "fused_packet_sites",
            "active_endpoints",
            "site_transport",
            "site_polynomial",
            "representative_derivatives",
            "signed_work",
            "bond_packet_edges",
            "sender_table_rows",
            "site_panel_rows",
            "receiver_index",
            "receiver_host_bytes",
        ):
            if key in info or key in gpu:
                report[key] = info.get(key, gpu.get(key))
    return report
