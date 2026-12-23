"""NequIP native equivariant convolutions on independent image slots."""

import os
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ._trained import TrainedBackend, default_dtype, incoming_edges, model_source

# These packages contain executable Python as well as weights. See Zenodo 18775904.
_PACKAGES = {
    "63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa": "NequIP-OAM-S",
    "3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328": "NequIP-OAM-M",
    "5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f": "NequIP-OAM-L",
}


def _saved(source):
    from nequip.model.saved_models import load_saved_model

    with default_dtype(torch.float64):
        # Raw Lightning checkpoints rebuild modules from their training
        # configurations. NequIP's builder requires global initialization.
        if source.suffix == ".ckpt":
            from nequip.utils.global_state import global_state_initialized, set_global_state

            if not global_state_initialized():
                py_state, np_state = random.getstate(), np.random.get_state()
                seeds = {k: os.environ.get(k) for k in ("PL_GLOBAL_SEED", "PL_SEED_WORKERS")}
                try:
                    set_global_state()
                finally:
                    random.setstate(py_state)
                    np.random.set_state(np_state)
                    for key, value in seeds.items():
                        if value is not None:
                            os.environ[key] = value
                        else:
                            os.environ.pop(key, None)
        return load_saved_model(str(source), compile_mode="eager", model_key=None)


def _load(checkpoint, sha256, trust_checkpoint, model_key):
    suffix = (
        ".ckpt"
        if not isinstance(checkpoint, torch.nn.Module) and Path(checkpoint).suffix == ".ckpt"
        else ".nequip.zip"
    )
    with model_source(
        checkpoint, _PACKAGES, sha256=sha256, trust_checkpoint=trust_checkpoint, suffix=suffix
    ) as (source, digest):
        if version("nequip") != "0.19.2" or version("e3nn") != "0.6.0":
            raise ValueError("requires nequip 0.19.2 and e3nn 0.6.0 in the NequIP environment")
        if isinstance(source, torch.nn.Module):
            models = source if isinstance(source, torch.nn.ModuleDict) else {"sole_model": source}
        else:
            models = _saved(source)
        if model_key is None and len(models) == 1:
            model_key = next(iter(models))
        if model_key not in models:
            raise ValueError(f"choose a NequIP model_key from {list(models)}")
        net = models[model_key]

    # .double() alone leaves explicit internal casts intact, including
    # the output dtypes of spherical harmonics, Bessel encoding and ZBL.
    for module in net.modules():
        for key in ("model_dtype", "_output_dtype", "out_dtype"):
            if getattr(module, key, None) is torch.float32:
                setattr(module, key, torch.float64)
    return net, model_key, digest


def _kind(module):
    # PackageImporter prefixes module names with <torch_package_N>.
    origin = type(module).__module__
    if origin.startswith("<torch_package_"):
        origin = origin.partition(".")[2]
    if not origin.startswith("nequip.nn."):
        raise ValueError(f"unexpected NequIP module {origin}.{type(module).__name__}")
    return type(module).__name__


def _split(net):
    """Identify the local stages in the actual eager network.

    A torch.package has its own class identities. Check the NequIP class
    names and their order, including the modules after the last interaction.
    """
    if _kind(net) != "GraphModel" or getattr(net, "is_compile_graph_model", False):
        raise ValueError("expected a native eager NequIP GraphModel")
    model = net.model
    if _kind(model) == "ForceStressOutput":
        model = model.func
    if _kind(model) != "SequentialGraphNetwork":
        raise ValueError("expected NequIP SequentialGraphNetwork")
    modules = list(model.children())
    names = [_kind(m) for m in modules]
    if names.count("NodeTypeEmbed") != 1:
        raise ValueError("expected a fixed NequIP atom-type embedding")
    embedding = modules[names.index("NodeTypeEmbed")]
    if not embedding.set_features or getattr(embedding, "do_categorical_graph_field_embed", False):
        raise ValueError("expected fixed NequIP atom features without graph conditioning")
    # Packages place type_embed before or after the independent edge basis.
    if not names.count("ConvNetLayer"):
        raise ValueError("expected at least one NequIP convolution")
    start = names.index("ConvNetLayer")
    end = start + names.count("ConvNetLayer")
    edges = [m for m in modules[:start] if m is not embedding]
    edge_types = [_kind(m) for m in edges]
    required = ["SphericalHarmonicEdgeAttrs", "EdgeLengthNormalizer", "BesselEdgeLengthEncoding"]
    if (
        embedding not in modules[:start]
        or edge_types not in (required, required + ["ApplyFactor"])
        or any(n != "ConvNetLayer" for n in names[start:end])
    ):
        raise ValueError(f"unsupported NequIP embedding or convolution sequence {names}")
    layers = modules[start:end]
    for layer in layers:
        if (
            _kind(layer.conv) != "InteractionBlock"
            or _kind(layer.conv.tp_scatter) != "TensorProductScatter"
            or _kind(layer.conv.ghost_exchange) != "NoOpGhostExchangeModule"
        ):
            raise ValueError("expected local, unfused NequIP interaction blocks")
    outputs = names[end:-1]
    if (
        not outputs
        or outputs[0] not in ("ScalarMLP", "AtomwiseLinear")
        or outputs[1:] not in ([], ["PerTypeScaleShift"], ["ZBL"], ["PerTypeScaleShift", "ZBL"])
        or names[-1] != "AtomwiseReduce"
        or modules[-1].reduce != "sum"
        or modules[-1].field != "atomic_energy"
        or modules[-1].out_field != "total_energy"
        or modules[-1].constant != 1.0
    ):
        raise ValueError(f"unsupported NequIP readout or energy reduction {names[end:]}")
    readout = modules[end:-1]
    if readout[0].field != "node_features" or readout[0].out_field != "atomic_energy":
        raise ValueError("expected a NequIP readout from node features to atomic energy")
    for module in readout[1:]:
        if _kind(module) == "PerTypeScaleShift" and (
            module.field != "atomic_energy" or module.out_field != "atomic_energy"
        ):
            raise ValueError("expected per-type scaling of atomic energy")
    return embedding, edges, layers, readout


class NequIP(TrainedBackend):
    """Local NequIP GNN from an eager .nequip.zip or a training .ckpt."""

    name = "nequip"
    packages = ("nequip",)

    def __init__(
        self,
        checkpoint,
        *,
        device="cpu",
        tile=256,
        row_batch=None,
        sha256=None,
        trust_checkpoint=False,
        model_key=None,
        species_map=None,
    ):
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch)
        net, self.model_key, self.sha256 = _load(checkpoint, sha256, trust_checkpoint, model_key)
        self.embed, self.edges, self.layers, self.readout = _split(net)
        self.depth = len(self.layers)
        self.cutoff = float(net.metadata["r_max"])
        self._types(net, species_map)
        self._prepare(net)

    def _types(self, net, species_map):
        from ase.data import atomic_numbers
        from nequip.nn.embedding.utils import cutoff_str_to_fulldict

        names = list(net.type_names)
        normalizer = self.edges[1]
        if (
            len(set(names)) != len(names)
            or not names
            or len(names) != self.embed.num_types
            or float(normalizer.r_max) != self.cutoff
        ):
            raise ValueError("inconsistent NequIP type or cutoff metadata")
        if species_map is None:
            species_map = {s: s for s in names}
        if (
            not isinstance(species_map, dict)
            or not species_map
            or any(
                symbol not in atomic_numbers or name not in names
                for symbol, name in species_map.items()
            )
        ):
            raise ValueError(f"provide species_map from chemical symbols to NequIP types {names}")
        self.species_map = dict(species_map)
        self.species = {atomic_numbers[s]: names.index(t) for s, t in species_map.items()}
        self.type_cutoffs = cutoff_str_to_fulldict(net.metadata.get("per_edge_type_cutoff"), names)
        if bool(self.type_cutoffs) != bool(self.edges[1]._per_edge_type):
            raise ValueError("inconsistent NequIP per-edge cutoff metadata")
        if self.type_cutoffs:
            limits = np.array([[self.type_cutoffs[a][b] for b in names] for a in names])
            reciprocal = normalizer._rmax_recip.detach().double().cpu().numpy()
            if not np.all((limits > 0) & (limits <= self.cutoff)) or not np.allclose(
                reciprocal, 1 / limits.ravel(), atol=0.0, rtol=2e-7
            ):
                raise ValueError("invalid NequIP per-edge cutoffs or inconsistent normalization")
            self.pair_cutoffs = np.full((119, 119), self.cutoff)
            for i, a in self.species.items():
                for j, b in self.species.items():
                    self.pair_cutoffs[i, j] = self.type_cutoffs[names[a]][names[b]]

    def _inputs(self, types):
        from nequip.data import AtomicDataDict as keys

        initial = self.embed({keys.ATOM_TYPE_KEY: types})
        attrs = initial[keys.NODE_ATTRS_KEY]

        def step(k, sites, state, vectors):
            data = {
                keys.ATOM_TYPE_KEY: types[sites],
                keys.EDGE_INDEX_KEY: incoming_edges(sites),
                keys.EDGE_VECTORS_KEY: vectors,
                keys.NODE_ATTRS_KEY: attrs[sites],
                keys.NODE_FEATURES_KEY: state,
            }
            # Bond derivatives enter at every convolution. Row zero alone
            # receives messages and contributes to the receiver site energy.
            for module in self.edges:
                data = module(data)
            data = self.layers[k - 1](data)
            if k < self.depth:
                return data[keys.NODE_FEATURES_KEY][0]
            for module in self.readout:
                data = module(data)
            return data[keys.PER_ATOM_ENERGY_KEY][0]

        return initial[keys.NODE_FEATURES_KEY], step

    def _details(self):
        return {
            "model": _PACKAGES.get(self.sha256, "NequIP"),
            "model_key": self.model_key,
            "species_map": dict(self.species_map),
            "type_names": list(self.model.type_names),
            "per_edge_type_cutoff": self.type_cutoffs,
            "pair_repulsion": "ZBL" if type(self.readout[-1]).__name__ == "ZBL" else None,
            "readouts": [type(m).__name__ for m in self.readout],
            "interactions": [type(layer).__name__ for layer in self.layers],
        }
