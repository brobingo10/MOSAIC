"""Separate checkpoint readers for the published native energy controls."""

import hashlib
import sys
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from mosaic import _native

# Independent graph specifications for the published controls.
# Do not infer the walk radius from the implementation under test.
MACE = {
    "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736": (6.0, 2),
    "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a": (6.0, 2),
    "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47": (6.0, 2),
    "d62ff8f293664e6556cfa49364b28ee72a70cf1e6150f3c111a578397fed609d": (6.0, 2),
}

NEQUIP = {
    "63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa": (4.5, 2),
    "3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328": (6.0, 4),
    "5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f": (6.0, 6),
}


SEVENNET = {
    "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36": (5.0, 5),
    "5d389fafd512e6ae2830d74d0b66ffc49a55d3832653ff8e7bf7f1343013c1d1": (5.0, 5),
    "81791329b37d445f46b531578c182c41792d98c7814222c9e5dde276402225fd": (5.0, 5),
    "a7ff190d41efe5b8317a03d20a468e4036a1a3e64e0b14fdbab64ac3f4bfc09d": (5.0, 5),
    "ca81bd3aac9fc2696c93dd386615f5a0fe41b92ab9ed7f69fa9526baaa9bab64": (6.0, 5),
    "771543388f360d2762e09f62de685bfb85e9f637a06575f2545f03974d6f0522": (6.0, 12),
}


def _native_sevennet(path):
    from sevenn.util import load_checkpoint

    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() not in SEVENNET:
        raise ValueError("unexpected reference checkpoint")
    with TemporaryDirectory() as tmp:
        cp = Path(tmp) / "reference.pth"
        cp.write_bytes(blob)
        # Independently invoke the original SevenNet checkpoint builder.
        with redirect_stdout(sys.stderr):
            model = load_checkpoint(cp).build_model()
    model.set_is_batch_data(False)
    return model.eval().double().requires_grad_(False)


def _native_nequip(path):
    from nequip.model.saved_models import load_saved_model

    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest not in NEQUIP:
        raise ValueError("unexpected reference checkpoint")
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "native.nequip.zip"
        package.write_bytes(blob)
        net = load_saved_model(str(package), compile_mode="eager")
    net.eval().double().requires_grad_(False)
    # Independent of the adapter's named casts, promote every dtype attribute
    # on the complete graph model. Leave the energy network in evaluation mode.
    for module in net.modules():
        for key, value in vars(module).items():
            if value is torch.float32:
                setattr(module, key, torch.float64)
    # The packaged ForceStressOutput consumes the graph in eval mode. Set only
    # its create_graph flag so we can differentiate the original total energy.
    net.model.training = True
    if float(net.metadata["r_max"]) != NEQUIP[digest][0]:
        raise ValueError("unexpected native NequIP cutoff")
    return net


def load_native(backend, path):
    """Reopen a published checkpoint independently, with its stored constants."""
    if backend == "nequip":
        return _native_nequip(Path(path).expanduser())
    if backend == "sevennet":
        return _native_sevennet(Path(path).expanduser())
    expected = {
        "mace": MACE.keys(),
        "tace": {"448ff14c92d0fe29b8f038e98ffad02bccfc77012d85cc29cc2e7a7a8b1e4a5a"},
    }
    with Path(path).expanduser().open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() not in expected[backend]:
            raise ValueError("unexpected reference checkpoint")
        stream.seek(0)
        if backend == "mace":
            with redirect_stdout(sys.stderr):
                import mace  # noqa: F401

                model = torch.load(stream, map_location="cpu", weights_only=False)
        else:
            from tace.lightning import create_model
            from tace.utils.utils import torch_default_dtype

            config = torch.load(stream, map_location="cpu", weights_only=True)
            weights = config.pop("state_dict")
            with torch_default_dtype(torch.float32):
                model = create_model(**config)
            model.load_state_dict(weights, strict=True)
            model.reset_target_property(["energy"])
    return model.eval().double().requires_grad_(False)


def tace_energy(net, atoms):
    from tace.dataset.graph import from_atoms
    from tace.dataset.quantity import KeySpecification
    from tace.utils.utils import torch_default_dtype
    from torch_geometric.data import Batch

    with torch_default_dtype(torch.float64):
        graph = from_atoms(
            net.get_torch_element(),
            atoms,
            net.get_cutoff(),
            max_neighbors=net.get_max_neighbors(),
            keyspec=KeySpecification.from_defaults(),
            target_property=[],
            embedding_property=[],
            training=False,
            neighborlist_backend="matscipy",
        )
        batch = Batch.from_data_list([graph])
        x = batch.positions.requires_grad_()
        energy = net(batch)["energy"].sum()
    return energy, x


def energy_fn(backend, model, *, head=None, modal=None):
    if backend == "mace":
        return partial(_native.mace_energy, model, head=head)
    if backend == "nequip":
        return partial(_native.nequip_energy, model)
    if backend == "sevennet":
        return partial(_native.sevennet_energy, model, modal=modal)
    if backend == "tace":
        return partial(tace_energy, model)
    raise ValueError(backend)


def direct(backend, model, atoms, repeats, *, head=None, modal=None):
    return _native.direct(energy_fn(backend, model, head=head, modal=modal), atoms, repeats)


def skew_cell(backend, model, atoms, normal, p):
    return _native.skew_cell(energy_fn(backend, model), atoms, normal, p)
