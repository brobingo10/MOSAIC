"""Non-executing NequIP probes. No torch, numpy, YAML or checkpoint imports."""

import math
import re
from zipfile import BadZipFile, ZipFile

from ._bundle import read_json_object


def legacy_state(names):
    """Match a coherent set of pre-0.7 layer names, including wrapper prefixes."""
    # scale_by, shift_by and _empty alone occur in unrelated models.
    signatures = (
        (
            "chemical_embedding.linear.weight",
            "radial_basis.basis.bessel_weights",
            "layer0_convnet.conv.linear_1.weight",
            "output_hidden_to_scalar.linear.weight",
        ),
        (
            "typeembed.type_embeddings",
            "radial_basis.bessel_weights",
            "allegro.latents.0._forward._weight_0",
            "edge_eng._module._forward._weight_0",
        ),
    )
    for suffix, *others in signatures:
        for key in names:
            if key == suffix or key.endswith("." + suffix):
                prefix = key.removesuffix(suffix)
                if all(prefix + name in names for name in others):
                    return True
    return False


def legacy_script(archive, entries):
    """Return validated scalar extras for an older NequIP deployment."""
    if not {"extra/type_names", "extra/r_max"} <= entries.keys():
        return None
    old_code = bool(
        {
            "code/__torch__/nequip/nn/_graph_mixin.py",
            "code/__torch__/nequip/nn/_graph_model.py",
            "code/__torch__/nequip/nn/_rescale.py",
        }
        & entries.keys()
    )
    if "extra/nequip_version" not in entries and not old_code:
        return None

    def field(key):
        member = archive.getinfo(entries["extra/" + key])
        if member.file_size > 16384:
            raise ValueError("oversize NequIP script attribute")
        return archive.read(member).decode("ascii").strip()

    version = field("nequip_version") if "extra/nequip_version" in entries else ""
    if version and not re.fullmatch(r"0\.[0-6]\.\d+(?:[a-zA-Z.+-][\w.+-]*)?", version):
        return None
    # Current scripts can include _graph_mixin.py as well. With a dtype
    # field only an explicit legacy version overrides the modern contract.
    if not version and (not old_code or "extra/model_dtype" in entries):
        return None
    names = field("type_names").split()
    cutoff = float(field("r_max"))
    if (
        not names
        or len(set(names)) != len(names)
        or not all(name.isprintable() for name in names)
        or not math.isfinite(cutoff)
        or cutoff <= 0
        or ("extra/n_species" in entries and int(field("n_species")) != len(names))
    ):
        raise ValueError("inconsistent legacy NequIP species or cutoff metadata")
    return {"type_names": names, "r_max": cutoff, "nequip_version": version or None}


def nequip_npz(archive, entries):
    """Corroborate an MLIP configuration with names in the inner NPZ directory.

    Never extract the ZIP or load arrays. Limit the expanded nested container
    because seeking in a compressed ZipExtFile may decompress its entire contents.
    """
    if not {"hyperparams.json", "params.npz"} <= entries.keys():
        return False
    if archive.getinfo(entries["params.npz"]).file_size > 64 << 20:
        return False
    try:
        with archive.open(entries["hyperparams.json"]) as stream:
            metadata = read_json_object(stream)
        config, data = metadata.get("config"), metadata.get("dataset_info")
        if not (
            isinstance(config, dict)
            and isinstance(config.get("node_irreps"), str)
            and config["node_irreps"]
            and all(
                type(config.get(k)) is int and config[k] >= minimum
                for k, minimum in (("num_layers", 1), ("l_max", 0), ("num_bessel", 1))
            )
            and isinstance(data, dict)
            and isinstance(data.get("atomic_energies_map"), dict)
            and type(cutoff := data.get("cutoff_distance_angstrom")) in (int, float)
            and math.isfinite(cutoff)
            and cutoff > 0
        ):
            return False
        layer = re.compile(r"params#mlip_network#NequipBlock_\d+#NequipLayer_\d+#.+\.npy")
        with archive.open(entries["params.npz"]) as stream, ZipFile(stream) as arrays:
            return any(layer.fullmatch(name) for name in arrays.namelist())
    except (BadZipFile, ValueError, RecursionError):
        return False
