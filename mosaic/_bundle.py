"""Non-executing discovery and private snapshots of local checkpoint directories."""

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

MAX_HEADER = 4 << 20
_SINGLE = ("model.safetensors", "pytorch_model.bin")
_INDEX = tuple(k + ".index.json" for k in _SINGLE)


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate key in checkpoint JSON")
    return values


def read_object(path):
    with path.open("rb") as stream:
        return read_json_object(stream)


def read_json_object(stream):
    """Apply the same size and duplicate-key checks to loose and archived metadata."""
    data = stream.read(MAX_HEADER + 1)
    if len(data) > MAX_HEADER:
        raise ValueError("checkpoint metadata exceeds 4 MiB")
    result = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(result, dict) or not result:
        raise ValueError("expected a nonempty checkpoint JSON object")
    return result


def _member(root, name):
    if (
        not isinstance(name, str)
        or name in ("", ".", "..")
        or any(s in name for s in ("/", "\\", ":", "\0"))
    ):
        raise ValueError("checkpoint members must be simple filenames")
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular checkpoint member {name!r}")
    return path


@dataclass(frozen=True)
class Bundle:
    directory: Path
    index: str | None
    weights: tuple[str, ...]
    config: bool

    @property
    def members(self):
        names = list(self.weights)
        if self.index:
            names.append(self.index)
        if self.config:
            names.append("config.json")
        return names

    def snapshot(self, directory):
        directory.mkdir()
        for name in self.members:
            shutil.copyfile(_member(self.directory, name), directory / name)
        # A changing source index cannot add files to the authorized set.
        copy = discover(directory / self.index if self.index else directory)
        if copy is None or copy.members != self.members:
            raise ValueError("checkpoint members changed during snapshot")
        return copy

    def inspect(self):
        from ._mace_script import head_metadata
        from ._nequip_metadata import legacy_state
        from .checkpoints import (
            _diagnostics,
            _fingerprints,
            _inspect_file,
            _legacy_weights,
            _weights_backend,
        )

        families = set()
        legacy = allegro = False
        if self.index:
            names = set(read_object(self.directory / self.index)["weight_map"])
            families.update(_fingerprints(names))
            legacy = legacy_state(names)
            allegro = any("allegro." in key for key in names)
        formats, hashes = set(), {}
        head_lists = set()
        embedded = False
        for name in self.members:
            path = _member(self.directory, name)
            if name in (self.index, "config.json"):
                with path.open("rb") as stream:
                    hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                continue
            info = _inspect_file(path)
            if heads := info.get("metadata", {}).get("heads"):
                head_lists.add(tuple(heads))
            legacy |= _legacy_weights(info)
            allegro |= bool(info.get("metadata", {}).get("allegro"))
            hashes[name] = info["sha256"]
            families.update(info["candidates"])
            if info["format"] == "safetensors":
                formats.add("safetensors")
                embedded |= info.get("architecture") == "embedded"
            elif info["format"] in ("torch-state", "torch-checkpoint", "nequip-legacy-state"):
                formats.add("torch")
            else:
                raise ValueError("expected tensor weights in each checkpoint member")
        if len(formats) != 1:
            raise ValueError("mixed PyTorch and safetensors shards")
        if self.config:
            cfg = read_object(self.directory / "config.json")
            if "format" in cfg:
                families.add(_weights_backend(cfg))
                embedded |= bool(cfg.get("config"))
                cfg = cfg.get("config", {})
            else:
                embedded = True
            allegro |= cfg.get("_target_") == "allegro.model.AllegroModel"
            if meta := head_metadata(cfg.get("heads")):
                head_lists.add(tuple(meta["heads"]))
        metadata = {"layout": "nequip-legacy-state"} if legacy else {}
        if families == {"nequip"} and allegro:
            metadata["allegro"] = True
        if families == {"mace"} and len(head_lists) == 1:
            metadata = {"heads": list(head_lists.pop())}
        raw = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(b"mosaic.bundle/1\0" + raw).hexdigest()
        return _diagnostics(
            {
                "backend": next(iter(families)) if len(families) == 1 else None,
                "candidates": sorted(families),
                "format": formats.pop() + ("-index" if self.index else "-directory"),
                "sha256": digest,
                "sha256_kind": "bundle",
                "known_model": None,
                "requires_trust": True,
                "index": self.index,
                "weight_files": list(self.weights),
                "members": hashes,
                **({"architecture": "embedded"} if embedded else {}),
                **({"metadata": metadata} if metadata else {}),
            }
        )


def discover(path):
    """A directory selects one standard layout. An index can also be passed directly."""
    if path.is_dir():
        names = [k for k in (*_INDEX, *_SINGLE) if (path / k).exists()]
        if len(names) != 1:
            raise ValueError(
                "expected one model.safetensors, pytorch_model.bin or associated weight index"
            )
        entry = _member(path, names[0])
        config = (path / "config.json").exists()
        if entry.name in _SINGLE:
            return Bundle(path, None, (entry.name,), config)
    else:
        # Detect an index by its JSON content, independent of the suffix.
        if not path.is_file() or path.stat().st_size > MAX_HEADER:
            return None
        with path.open("rb") as stream:
            if not stream.read(32).lstrip().startswith(b"{"):
                return None
            stream.seek(0)
            if b'"weight_map"' not in stream.read(MAX_HEADER):
                return None
        entry = path
        path = entry.parent
        config = (path / "config.json").exists()
    if entry.name == "config.json":
        raise ValueError("the checkpoint index cannot also be config.json")
    table = read_object(_member(path, entry.name)).get("weight_map")
    if not isinstance(table, dict) or not table:
        raise ValueError("expected a nonempty weight_map in the checkpoint index")
    names = set()
    for name in table.values():
        if not isinstance(name, str):
            raise TypeError("expected a checkpoint filename in weight_map")
        if name not in names:
            _member(path, name)
            if name in ("config.json", entry.name):
                raise ValueError("checkpoint index cannot refer to its metadata as weights")
            names.add(name)
    return Bundle(path, entry.name, tuple(sorted(names)), config)
