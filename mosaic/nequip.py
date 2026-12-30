"""NequIP native equivariant convolutions on independent image slots."""

import os
import random
from importlib.metadata import version

import numpy as np
import torch

from ._bundle import MAX_HEADER
from ._pickle_metadata import nequip_training
from ._trained import TrainedBackend, default_dtype
from ._weights import model_source, restore
from .checkpoints import NEQUIP as _PACKAGES
from .checkpoints import _CheckpointError


def _initialize():
    """Initialize the native builder without changing the caller's random seeds."""
    from nequip.utils.global_state import global_state_initialized, set_global_state

    if global_state_initialized():
        return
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


def _saved(source):
    from nequip.model.saved_models import load_saved_model

    with default_dtype(torch.float64):
        if source.suffix == ".ckpt":
            _initialize()
        return load_saved_model(str(source), compile_mode="eager", model_key=None)


def _from_config(config, state):
    """Build an explicit, resolved native model config, never a training job."""
    from nequip import model as builders

    target = config.pop("_target_", None)
    if not {"r_max", "type_names", "seed", "model_dtype"} <= config.keys():
        raise ValueError(
            "supply a complete NequIP model config with type names, seed, dtype and r_max"
        )
    supported = {
        "nequip.model.NequIPGNNModel": builders.NequIPGNNModel,
        "nequip.model.FullNequIPGNNModel": builders.FullNequIPGNNModel,
        "nequip.model.PresetNequIPGNNModel": builders.PresetNequIPGNNModel,
    }
    if target == "allegro.model.AllegroModel":
        from allegro.model import AllegroModel

        supported[target] = AllegroModel
    if target not in supported:
        raise ValueError("expected a supported NequIP or Allegro model _target_")

    def check(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.startswith("_") and not (
                    key == "_target_"
                    and value
                    in (
                        "allegro.nn.TwoBodyBesselScalarEmbed",
                        "nequip.nn.pair_potential.ZBL",
                        "nequip.nn.embedding.PolynomialCutoff",
                    )
                ):
                    raise ValueError("unsupported nested NequIP constructor option")
                check(value)
        elif isinstance(obj, (tuple, list)):
            for value in obj:
                check(value)
        elif isinstance(obj, str) and "${" in obj:
            raise ValueError("NequIP config must be fully resolved")

    check(config)
    with default_dtype(torch.float64):
        _initialize()
        return supported[target](**config)


def _training_map(source, names, config):
    """Read a single explicit mapper from the authorized training metadata.

    Never instantiate data pipelines or evaluate Hydra expressions. Only
    use the top-level transform list shared by all the training frames.
    """
    if source.info["format"] == "nequip-package":
        from zipfile import ZipFile

        import yaml

        with ZipFile(source.path) as archive:
            paths = [s for s in archive.namelist() if s.partition("/")[2] == "model/config.yaml"]
            if len(paths) != 1 or archive.getinfo(paths[0]).file_size > MAX_HEADER:
                return None
            try:
                config = yaml.safe_load(archive.read(paths[0]))
            except yaml.YAMLError:
                return None
    if not isinstance(config, dict) or not isinstance(config.get("data"), dict):
        return None
    transforms = config["data"].get("transforms")
    if not isinstance(transforms, (tuple, list)):
        return None
    mappers = [
        t
        for t in transforms
        if isinstance(t, dict)
        and (
            t.get("_target_") == "nequip.data.transforms.ChemicalSpeciesToAtomTypeMapper"
            or "chemical_species_to_atom_type_map" in t
        )
    ]
    if len(mappers) != 1:
        return None
    mapper = mappers[0]
    mapping = mapper.get("chemical_species_to_atom_type_map")
    if (
        mapper.get("_target_") != "nequip.data.transforms.ChemicalSpeciesToAtomTypeMapper"
        or mapper.get("model_type_names") != names
        or not isinstance(mapping, dict)
        or not all(isinstance(t, str) for t in mapping.values())
        or set(mapping.values()) != set(names)
    ):
        return None
    return dict(mapping)


def _template_channels(template):
    """Older Allegro states omit the script's non-fitted channel maps.

    These depend on the actual irreps and normalization. Use both matrices
    from the explicit deployment, never regenerate them from weight shapes.
    """
    keys = set()
    for path, core in template.named_modules():
        if _name(core) != "Allegro_Module":
            continue
        _kind(core)
        for role in ("_edge_weighter", "_env_weighter"):
            layer = getattr(core, role, None)
            if layer is None or _kind(layer) != "MakeWeightedChannels":
                continue
            matrix = dict(layer.named_buffers(recurse=False)).get("_rtoi")
            if matrix is not None and matrix.ndim == 2 and matrix.shape[0] == layer._num_irreps:
                keys.add(f"{path}.{role}._rtoi")

    def migrate(expected, state, conversion):
        if len(keys) == 2 and expected.keys() - state.keys() == keys:
            state.update((k, expected[k]) for k in keys)
            conversion["template_channel_buffers"] = sorted(keys)
        return state

    return migrate


def _load(checkpoint, sha256, trust_checkpoint, model_key, infer_types):
    # TorchScript deepcopy does not retain Python attributes. Retain only
    # the validated deployment extras on a live model or explicit template.
    template = (
        checkpoint
        if isinstance(checkpoint, torch.nn.Module)
        else getattr(checkpoint, "template", None)
    )
    legacy_info = getattr(template, "_mosaic_legacy", None)
    with model_source(checkpoint, "nequip", sha256=sha256, trust_checkpoint=trust_checkpoint) as (
        source,
        digest,
    ):
        if version("nequip") != "0.19.2" or version("e3nn") != "0.6.0":
            raise ValueError("requires nequip 0.19.2 and e3nn 0.6.0 in the NequIP environment")
        fmt = None if isinstance(source, torch.nn.Module) else source.info["format"]
        native = fmt == "nequip-package" or (
            fmt == "lightning" and source.info.get("metadata", {}).get("training") == "nequip"
        )
        training = None
        if fmt == "nequip-legacy-torchscript":
            if source.config is not None or source.template is not None:
                raise ValueError("a NequIP script already contains its architecture")
            try:
                script = torch.jit.load(str(source.path), map_location="cpu")
            except RuntimeError as exc:
                raise _CheckpointError(
                    "unsupported_format",
                    "Cannot read this legacy NequIP graph. Export an unfrozen deployment "
                    "with compatible standard operators.",
                ) from exc
            legacy_info = source.info["metadata"], digest
            models = {"sole_model": script}
        elif fmt == "nequip-torchscript":
            if source.config is not None or source.template is not None:
                raise ValueError("a NequIP script already contains its architecture")
            fields = {k: "" for k in ("type_names", "r_max", "model_dtype", "per_edge_type_cutoff")}
            script = torch.jit.load(str(source.path), map_location="cpu", _extra_files=fields)
            if not hasattr(script, "_metadata") or any(
                v.decode("ascii") != script._metadata.get(k, "") for k, v in fields.items() if v
            ):
                raise ValueError("missing or conflicting NequIP script metadata")
            models = {"sole_model": script}
        elif native and source.template is None:
            if source.config is not None:
                raise ValueError(
                    "a native NequIP package or Lightning file supplies its own configuration"
                )
            if fmt == "lightning":
                # The official loader executes a trainer selected by the
                # checkpoint. Verify the full record with restricted loading
                # first, even when no species mapping is requested.
                training = nequip_training(
                    torch.load(source.path, map_location="meta", weights_only=True)
                )
                if training is None:
                    raise _CheckpointError("unsupported_format", "Invalid NequIP trainer metadata.")
            models = _saved(source.path)
        else:
            migrate = _template_channels(template) if legacy_info is not None and fmt else None
            net = restore(source, _from_config, migrate=migrate)
            models = net if isinstance(net, torch.nn.ModuleDict) else {"sole_model": net}
        if model_key is None and len(models) == 1:
            model_key = next(iter(models))
        if model_key not in models:
            raise ValueError(f"choose a NequIP model_key from {list(models)}")
        net = models[model_key]
        if legacy_info is not None:
            metadata, deployment_sha256 = legacy_info
            names = metadata["type_names"]
            if hasattr(net, "type_names") and list(net.type_names) != names:
                raise ValueError("conflicting legacy NequIP type order")
            net.type_names = list(names)
            net.metadata = dict(metadata)
            net._mosaic_legacy = legacy_info
            if fmt is not None:
                source.conversion["nequip_version"] = metadata["nequip_version"]
                if source.template is not None:
                    source.conversion["template_script_sha256"] = deployment_sha256
        inferred = None
        if infer_types and native and len(models) == 1:
            inferred = _training_map(source, list(net.type_names), training)

    # .double() alone leaves explicit internal casts intact, including
    # the output dtypes of spherical harmonics, Bessel encoding and ZBL.
    legacy = legacy_info is not None
    if isinstance(net, torch.jit.ScriptModule) and not legacy:
        if not hasattr(net, "_metadata") or not list(net.children()):
            raise ValueError("need an unfrozen NequIP graph with named layers")
        net.metadata = dict(net._metadata)
    for module in net.modules():
        fields = ("model_dtype", "_output_dtype", "out_dtype")
        for key in fields + (("default_dtype",) if legacy else ()):
            dtype = getattr(module, key, None)
            if dtype is torch.float32 or (
                isinstance(module, torch.jit.ScriptModule) and dtype is not None
            ):
                setattr(module, key, torch.float64)
    return net, model_key, digest, inferred, legacy


def _name(module):
    return (
        module.original_name
        if isinstance(module, torch.jit.ScriptModule)
        else type(module).__name__
    )


def _kind(module):
    # PackageImporter prefixes module names with <torch_package_N>.
    origin = type(module).__module__
    if isinstance(module, torch.jit.ScriptModule):
        full = module._c._type().qualified_name()
        if ".nequip.nn." not in full and ".allegro.nn." not in full:
            raise ValueError(f"unexpected scripted NequIP module {full}")
        return _name(module)
    if origin.startswith("<torch_package_"):
        origin = origin.partition(".")[2]
    if not origin.startswith(("nequip.nn.", "allegro.nn.")):
        raise ValueError(f"unexpected NequIP module {origin}.{type(module).__name__}")
    return type(module).__name__


def _legacy_split(net):
    """Check a pre-0.7 script's actual, unfrozen local energy path."""
    import math

    model = net.model if _kind(net) == "GraphModel" else net
    scale = None
    if _kind(model) == "RescaleOutput":
        if model.has_shift or (
            model.has_scale
            and (model.scale_by.numel() != 1 or model.scale_keys.count("total_energy") != 1)
        ):
            raise ValueError("legacy NequIP needs additive energy and a scalar output scale")
        if model.has_scale:
            scale = model
        model = model.model
    if _kind(model) in ("StressOutput", "GradientOutput", "ForceStressOutput"):
        model = model.func
    if _kind(model) != "SequentialGraphNetwork":
        raise ValueError("expected an unfrozen legacy NequIP SequentialGraphNetwork")
    modules = list(model.children())
    names = [_kind(module) for module in modules]
    if (
        not names
        or names[-1] != "AtomwiseReduce"
        or modules[-1].reduce != "sum"
        or modules[-1].field != "atomic_energy"
        or modules[-1].out_field != "total_energy"
        or modules[-1].constant != 1.0
    ):
        raise ValueError("expected additive legacy NequIP atomic energy")
    if "Allegro_Module" in names:
        if names[:-1] == [
            "AllegroBesselBasis",
            "ProductTypeEmbedding",
            "SphericalHarmonicEdgeAttrs",
            "Allegro_Module",
            "ScalarMLP",
            "EdgewiseEnergySum",
            "PerSpeciesScaleShift",
        ]:
            radial, embedding, _, core, readout, _, shift = modules[:-1]
            if (
                radial.r_max != net.metadata["r_max"]
                or not math.isclose(float(core.r_max), radial.r_max, rel_tol=1e-7)
                or core.num_types != len(net.type_names)
                or embedding.num_types != len(net.type_names)
                or readout.field != "edge_features"
                or readout.out_field != "edge_energy"
                or list(shift.type_names) != net.type_names
                or shift.field != "atomic_energy"
                or shift.out_field != "atomic_energy"
            ):
                raise ValueError("inconsistent legacy Allegro cutoff, types or energy fields")
            return None, modules[:3], modules[3:4], modules[4:-1], None, scale
        layout = [
            "EdgeLengthNormalizer",
            "BesselEdgeLengthEncoding",
            "ProductTypeEmbedding",
            "SphericalHarmonicEdgeAttrs",
            "Allegro_Module",
            "ScalarMLP",
            "EdgewiseEnergySum",
            "PerTypeScaleShift",
        ]
        if (
            names[:8] != layout
            or names[8:-1] not in ([], ["ZBL"])
            or modules[5].field != "edge_features"
            or modules[5].out_field != "edge_energy"
            or modules[7].field != "atomic_energy"
            or modules[7].out_field != "atomic_energy"
            or modules[0].num_types != len(net.type_names)
            or scale is not None
        ):
            raise ValueError(f"unsupported legacy Allegro energy path {names}")
        return None, modules[:4], modules[4:5], modules[5:-1], None, None

    layout = [
        "OneHotAtomEncoding",
        "SphericalHarmonicEdgeAttrs",
        "RadialBasisEdgeEncoding",
        "AtomwiseLinear",
    ]
    depth = names.count("ConvNetLayer")
    end = 4 + depth
    if (
        not depth
        or names[:end] != layout + ["ConvNetLayer"] * depth
        or names[end : end + 2] != ["AtomwiseLinear", "AtomwiseLinear"]
        or names[end + 2 : -1] not in ([], ["PerSpeciesScaleShift"])
        or not modules[0].set_features
        or any(_kind(layer.conv) != "InteractionBlock" for layer in modules[4:end])
        or any(
            layer.field != "node_features" or layer.out_field != "node_features"
            for layer in (modules[3], modules[end])
        )
        or modules[end + 1].field != "node_features"
        or modules[end + 1].out_field != "atomic_energy"
    ):
        raise ValueError(f"unsupported legacy NequIP energy path {names}")
    radial = modules[2]
    if (
        _kind(radial.basis) != "BesselBasis"
        or _kind(radial.cutoff) != "PolynomialCutoff"
        or radial.basis.r_max != net.metadata["r_max"]
        or not math.isclose(radial.cutoff._factor, 1 / radial.basis.r_max, rel_tol=1e-12)
    ):
        raise ValueError("inconsistent legacy NequIP basis or cutoff")
    if names[-2] == "PerSpeciesScaleShift":
        shift = modules[-2]
        if (
            list(shift.type_names) != net.type_names
            or shift.field != "atomic_energy"
            or shift.out_field != "atomic_energy"
        ):
            raise ValueError("inconsistent legacy NequIP per-species readout")
    return modules[0], modules[1:3], modules[4:end], modules[end:-1], modules[3], scale


def _allegro(modules, names):
    """Allegro mixes edge features only within one center's environment.

    Internal tensor-product depth increases body order, not the number of
    spatial hops. The radial and type embeddings must be edge-local too.
    """
    layout = [
        "EdgeLengthNormalizer",
        "SequentialGraphNetwork",
        "ScalarMLP",
        "TwoBodySphericalHarmonicTensorEmbed",
        "Allegro_Module",
        "ScalarMLP",
        "EdgewiseReduce",
        "PerTypeScaleShift",
    ]
    if (
        names[:8] != layout
        or names[8:-1] not in ([], ["ZBL"], ["AddRadialCutoffToData", "ZBL"])
        or [_kind(m) for m in modules[1].children()]
        != ["BesselEdgeLengthEncoding", "ProductTypeEmbedding"]
        or modules[6].reduce != "sum"
        or modules[6].out_field != "atomic_energy"
        or modules[7].field != "atomic_energy"
        or modules[7].out_field != "atomic_energy"
    ):
        raise ValueError(f"unsupported Allegro energy path {names}")
    return None, modules[:4], modules[4:5], modules[5:-1]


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
    if (
        not modules
        or names[-1] != "AtomwiseReduce"
        or modules[-1].reduce != "sum"
        or modules[-1].field != "atomic_energy"
        or modules[-1].out_field != "total_energy"
        or modules[-1].constant != 1.0
    ):
        raise ValueError("expected additive atomic energy reduction")
    if "Allegro_Module" in names:
        return _allegro(modules, names)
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
        engine=None,
        sha256=None,
        trust_checkpoint=False,
        model_key=None,
        species_map=None,
    ):
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
        net, self.model_key, self.sha256, inferred, self.legacy = _load(
            checkpoint,
            sha256,
            trust_checkpoint,
            model_key,
            species_map is None and getattr(checkpoint, "automatic", False),
        )
        if inferred is not None:
            species_map = inferred
            self.source["species_map_source"] = "training transform"
        if self.legacy:
            try:
                (self.embed, self.edges, self.layers, self.readout, self.chemical, self.rescale) = (
                    _legacy_split(net)
                )
            except (ValueError, AttributeError) as exc:
                raise _CheckpointError(
                    "unsupported_format",
                    f"Unsupported legacy NequIP graph. {exc}. "
                    "Use an unfrozen local energy model with standard NequIP layers.",
                ) from exc
        else:
            self.embed, self.edges, self.layers, self.readout = _split(net)
        self.depth = len(self.layers)
        self.cutoff = float(net.metadata["r_max"])
        self._types(net, species_map)
        self.affine = (
            not self.legacy
            and self.embed is not None
            and all(
                _name(layer.conv.linear_1) == "Linear"
                and _name(layer.conv.linear_2) == "Linear"
                and _name(layer.conv.sc) in ("NoneType", "FullyConnectedTensorProduct")
                and _name(getattr(layer.conv, "avg_num_neighbors_norm", None))
                in ("NoneType", "AvgNumNeighborsNorm")
                for layer in self.layers
            )
        )
        self._prepare(net)

    def _types(self, net, species_map):
        from ase.data import atomic_numbers
        from nequip.nn.embedding.utils import cutoff_str_to_fulldict

        names = list(net.type_names)
        normalizer = self.edges[0 if self.embed is None else 1]
        if (
            len(set(names)) != len(names)
            or not names
            or (self.embed is not None and len(names) != self.embed.num_types)
            or (
                not (self.legacy and self.embed is not None)
                and float(normalizer.r_max) != self.cutoff
            )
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
        if self.legacy and self.embed is not None:
            self.type_cutoffs = None
            return
        self.type_cutoffs = cutoff_str_to_fulldict(net.metadata.get("per_edge_type_cutoff"), names)
        if bool(self.type_cutoffs) != bool(normalizer._per_edge_type):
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

    def _message_steps(self):
        from ._portable import _NQConvolution

        return [_NQConvolution(self, k) for k in range(self.depth)]

    def _inputs(self, types):
        from nequip.data import AtomicDataDict as keys

        if self.embed is None:

            def allegro(k, sites, state, vectors, edges, count):
                data = {
                    keys.ATOM_TYPE_KEY: types[sites],
                    keys.EDGE_INDEX_KEY: edges,
                    keys.EDGE_VECTORS_KEY: vectors,
                }
                if self.legacy:
                    # EdgewiseEnergySum determines the number of sites from pos.
                    # Bond vectors are already present and carry the derivatives.
                    data[keys.POSITIONS_KEY] = vectors.new_zeros((len(data[keys.ATOM_TYPE_KEY]), 3))
                for module in (*self.edges, *self.layers, *self.readout):
                    data = module(data)
                energy = data[keys.PER_ATOM_ENERGY_KEY][:count]
                if self.legacy and self.rescale is not None:
                    energy = energy * self.rescale.scale_by
                return energy

            return types[:, None].double(), allegro

        if self.legacy:
            # Old one-hot layers use pos only to choose the floating dtype.
            pos = torch.zeros((len(types), 3), dtype=torch.float64, device=types.device)
            initial = self.chemical(self.embed({"atom_types": types[:, None], "pos": pos}))
        else:
            initial = self.embed({keys.ATOM_TYPE_KEY: types})
        attrs = initial[keys.NODE_ATTRS_KEY]

        def step(k, sites, state, vectors, edges, count):
            data = {
                keys.ATOM_TYPE_KEY: types[sites],
                keys.EDGE_INDEX_KEY: edges,
                keys.EDGE_VECTORS_KEY: vectors,
                keys.NODE_ATTRS_KEY: attrs[sites],
                keys.NODE_FEATURES_KEY: state,
            }
            # Bond derivatives enter at every convolution.
            for module in self.edges:
                data = module(data)
            data = self.layers[k - 1](data)
            if k < self.depth:
                return data[keys.NODE_FEATURES_KEY][:count]
            for module in self.readout:
                data = module(data)
            energy = data[keys.PER_ATOM_ENERGY_KEY][:count]
            if self.legacy and self.rescale is not None:
                energy = energy * self.rescale.scale_by
            return energy

        return initial[keys.NODE_FEATURES_KEY], step

    def _details(self):
        return {
            "model": _PACKAGES.get(self.sha256, "Allegro" if self.embed is None else "NequIP"),
            "model_key": self.model_key,
            "species_map": dict(self.species_map),
            "type_names": list(self.model.type_names),
            "per_edge_type_cutoff": self.type_cutoffs,
            "pair_repulsion": "ZBL" if _name(self.readout[-1]) == "ZBL" else None,
            "readouts": [_name(m) for m in self.readout],
            "interactions": [_name(layer) for layer in self.layers],
        }
