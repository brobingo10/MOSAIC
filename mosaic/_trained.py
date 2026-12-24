"""Shared checkpoint handling and image construction for local PyTorch models."""

import hashlib
import json
import math
import pickle
import shutil
import sys
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import torch

from ._response import image_response
from ._support import Support, periodic_graph
from .ifc import Crystal, IFCs


@contextmanager
def default_dtype(dtype):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous)


def _state_digest(model):
    """Hash named tensors of a live model, before any dtype promotion."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("expected a model state of dense tensors")
        header = json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":"))
        h.update(header.encode("utf8") + b"\0")
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


@contextmanager
def model_source(checkpoint, published, *, sha256, trust_checkpoint, suffix):
    """Snapshot a live module or verify a private file before deserialization.

    File trust and architecture checks are independent. An explicit pin
    always wins. Copy live models before freezing, moving or converting.
    """
    if type(trust_checkpoint) is not bool:
        raise ValueError("trust_checkpoint must be a boolean")
    if isinstance(checkpoint, torch.nn.Module):
        if sha256 is not None or trust_checkpoint:
            raise ValueError("sha256 and trust_checkpoint apply only to files")
        with torch.random.fork_rng(devices=[]), redirect_stdout(sys.stderr):
            module = deepcopy(checkpoint)
            yield module, _state_digest(module)
        return
    if sha256 is not None and (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in sha256)
    ):
        raise ValueError("expected 64 hexadecimal characters for SHA-256")
    with TemporaryDirectory() as tmp:
        source = Path(checkpoint).expanduser()
        snapshot = Path(tmp) / ("model" + suffix)
        shutil.copyfile(source, snapshot)
        with snapshot.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha256 is not None:
            if digest != sha256.lower():
                raise ValueError("checkpoint SHA-256 mismatch")
        elif digest not in published and not trust_checkpoint:
            raise ValueError(
                "unknown checkpoint SHA-256. Model loading can execute code. "
                "For trusted files pass sha256= or trust_checkpoint=True "
                "(CLI --sha256 or --trust-checkpoint)"
            )
        # Native model constructors use random initializers and some libraries
        # print diagnostics to stdout. Preserve caller state and machine-readable CLI output.
        with torch.random.fork_rng(devices=[]), redirect_stdout(sys.stderr):
            try:
                yield snapshot, digest
            except (pickle.UnpicklingError, EOFError, BadZipFile) as exc:
                raise ValueError(
                    f"could not read a native {suffix} checkpoint from {source}"
                ) from exc


def incoming_edges(sites):
    """Center first, one private sender slot for every edge, including self-images."""
    j = torch.arange(1, len(sites), device=sites.device)
    return torch.stack((torch.zeros_like(j), j))


class TrainedBackend:
    """A local model with fixed node attributes and native one-hop receiver steps."""

    name: str
    model: torch.nn.Module
    sha256: str
    species: dict[int, int]
    cutoff: float
    depth: int
    packages: tuple[str, ...]
    pair_cutoffs = None  # optional table indexed by atomic numbers (center, neighbor)
    center_first = True

    def __init__(self, checkpoint, *, device, tile, row_batch=None):
        self.digest_kind = "state_dict" if isinstance(checkpoint, torch.nn.Module) else "file"
        if type(tile) is not int or tile <= 0:
            raise ValueError("tile must be a positive integer")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA device")
        self.tile = tile
        if row_batch is not None and (type(row_batch) is not int or row_batch <= 0):
            raise ValueError("row_batch must be a positive image count or None")
        if row_batch is not None and self.device.type != "cpu":
            raise ValueError("row_batch is supported on CPU only")
        self.row_batch = row_batch

    def _prepare(self, model):
        """Finish architecture inspection and freeze the energy network."""
        if self.depth < 1 or not math.isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("expected a local network with positive depth and cutoff")
        if not self.species or any(z < 1 or z > 118 or i < 0 for z, i in self.species.items()):
            raise ValueError("invalid atomic species map")
        self.model = model.eval().requires_grad_(False).double().to(self.device)
        for key, value in self.model.state_dict().items():
            if (
                isinstance(value, torch.Tensor)
                and value.is_floating_point()
                and not torch.isfinite(value).all()
            ):
                raise ValueError(f"nonfinite checkpoint tensor {key}")

    def _support(self, crystal):
        missing = set(map(int, crystal.numbers)) - self.species.keys()
        if missing:
            raise ValueError(
                f"unsupported element(s) for {self.name}: atomic numbers {sorted(missing)}"
            )
        i, j, shift, gap = periodic_graph(
            crystal.to_ase(), self.cutoff, pair_cutoffs=self.pair_cutoffs
        )
        # The shared planner shifts the receiver relative to the sender.
        # Center-first native graphs shift the neighbor instead.
        if self.center_first:
            i, j, shift = j, i, -shift
        # With directed cutoffs a site can send to neighbors even if it
        # receives no messages. Keep its feature updates and its position.
        return Support(len(crystal), i, j, shift, self.depth, allow_empty_receivers=True), gap

    def _details(self):
        raise NotImplementedError

    def _inputs(self, types):
        """Return fixed initial features and a differentiable one-receiver function."""
        raise NotImplementedError

    def describe(self):
        return dict(
            self._details(),
            backend=f"mosaic.{self.name}",
            sha256=self.sha256,
            sha256_kind=self.digest_kind,
            cutoff_A=self.cutoff,
            layers=self.depth,
            atomic_numbers=sorted(self.species),
            type_indices={str(z): i for z, i in sorted(self.species.items())},
            parameters=sum(p.numel() for p in self.model.parameters()),
        )

    def plan(self, crystal: Crystal):
        support, gap = self._support(crystal)
        return dict(support.cost(), cutoff_gap_A_capped=gap, architecture=self.describe())

    def build(self, crystal: Crystal) -> IFCs:
        support, gap = self._support(crystal)
        types = torch.tensor([self.species[z] for z in crystal.numbers], device=self.device)
        meta = dict(
            self.describe(),
            versions={k: version(k) for k in (*self.packages, "torch", "e3nn", "ase", "matscipy")},
            device=str(self.device),
            tile=self.tile,
            cutoff_gap_A_capped=gap,
        )
        with default_dtype(torch.float64):
            return self._build_on_support(crystal, support, types, meta)

    def _build_on_support(self, crystal, support, types, meta):
        embedding, step = self._inputs(types)
        return image_response(
            crystal, support, embedding, step, meta, tile=self.tile, row_batch=self.row_batch
        )
