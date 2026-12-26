"""Multi-radius Prophet networks with an initial geometry-dependent site state."""

import math
from importlib.metadata import version

import torch
from torch import nn

from ._trained import ReceiverLayers, default_dtype
from ._weights import model_source, restore
from .checkpoints import PROPHET


def _numbers(numbers):
    if (
        not isinstance(numbers, (list, tuple))
        or not numbers
        or not all(type(z) is int and 1 <= z <= 118 for z in numbers)
        or list(numbers) != sorted(set(numbers))
    ):
        raise ValueError("Prophet requires its sorted atomic_numbers for the species embedding")
    return list(numbers)


def _construct(config, state):
    from prophet.model import Prophet as Network

    config = dict(config)
    elements = _numbers(config.pop("atomic_numbers", None))
    energies = config.pop("atom_energies", None)
    if not isinstance(energies, dict) or any(str(z) not in energies for z in elements):
        raise ValueError("expected per-element Prophet reference energies")
    # These settings determine non-tensor parts of the function and must
    # not silently fall back to unrelated defaults of the constructor.
    required = {
        "model_name",
        "hidden_irreps",
        "lmax",
        "cutoffs",
        "n_layers",
        "radial_basis_size",
        "radial_mlp_size",
        "radial_mlp_layers",
        "radial_polynomial_p",
        "mlp_init_scale",
        "index_weights",
        "layer_norm",
        "shift",
        "scale",
        "avg_n_neighbors",
    }
    if not required <= config.keys() or config.keys() - required - {"use_denoising_pos"}:
        raise ValueError("expected the original Prophet constructor header")
    if config.get("use_denoising_pos") or config.get("index_weights"):
        raise ValueError("unsupported Prophet denoising or indexed weights")
    with default_dtype(torch.float32):
        model = Network(
            n_species=len(elements),
            atom_energies=[energies[str(z)] for z in elements],
            kernel=False,
            **config,
        )
    model.atomic_numbers = elements
    if any(".tp." in name for name, _ in model.named_parameters()):
        raise ValueError("expected parameter-free angular tensor products")
    return model


def _angular(expected, state, conversion):
    # Native Prophet archives omit the e3nn angular products. The only
    # missing entries we allow are constructor buffers of these operations.
    missing = expected.keys() - state.keys()
    generated = {k for k in expected if ".tp." in k}
    if generated and generated == missing:
        state.update((key, expected[key]) for key in generated)
        conversion["generated_angular_buffers"] = len(generated)
    return state


class _ProphetLayer(nn.Module):
    """The original scalar embedding is an input of every later edge filter."""

    def __init__(self, model, k, angular):
        super().__init__()
        self.width = model.layers[0].scalar_dim
        self.radii = tuple(model.cutoffs)
        self.expansion = getattr(model, "edge_radial_fn", None)
        self.size = model.radial_basis_size
        self.projection = model.rbf_proj2 if k else model.rbf_proj1
        self.layer = model.layers[k - 1] if k else None
        self.final = k == len(model.layers)
        if k:
            self.angular = angular
            self.residual = (
                self.layer.tpconv[0].linear_1.irreps_in.dim == self.layer.mix_irreps.irreps_out.dim
            )
        else:
            self.embed = model.node_z_emb_fn2
            self.combine = model.mc_proj
            self.update = model.update_mlp
        self.first = k == 1
        if self.final:
            self.readout = model.readout
            self.scale, self.shift = model.scale, model.shift
            self.register_buffer("offset", model.atom_energies)

    def forward(self, types, h, edges, r, centers):
        from prophet.model import bessel_basis, polynomial_cutoff

        d = r.norm(dim=1)
        n = centers.size(0)
        features = []
        if self.layer is not None:
            sh = self.angular(r)
            tensor = h if self.first else h[:, 2 * self.width :]
            scalar = h[:n, : self.width] if self.first else h[:n, self.width : 2 * self.width]
            updates = []
        initial = h[:, : self.width]
        for i, cutoff in enumerate(self.radii):
            mask = d < cutoff
            src, dst = edges[1, mask], edges[0, mask]
            distance = d[mask]
            basis = (
                self.expansion[i](distance)
                if self.expansion is not None
                else bessel_basis(distance, self.size, cutoff)
            )
            weight = self.projection[i](basis)
            window = polynomial_cutoff(distance, cutoff)[:, None]
            if self.layer is None:
                message = h[src] * weight * window
                features.append(torch.zeros_like(h[:n]).index_add(0, dst, message))
                continue
            # The sender transform acts on all features. Everything after
            # the tensor-product reduction is local to an active receiver.
            conv = self.layer.tpconv[i]
            radial = (initial[src] + initial[dst]) * weight * window
            msg = conv.tp(conv.linear_1(tensor)[src], sh[mask], conv.radial_mlp(radial))
            pool = msg.new_zeros((n, msg.size(1))).index_add(0, dst, msg)
            value = conv.linear_2(conv.sort(pool / math.sqrt(conv.avg_n_neighbors)))
            value = value + conv.skip(tensor[:n])
            if conv.layer_norm is not None:
                value = conv.layer_norm(value)
            result = self.layer.norm[i](conv.gate(value))
            s, u = self.layer.eq_ffn[i](result[:, : self.width], result)
            features.append(s)
            updates.append(u)
        if self.layer is None:
            total = self.combine(torch.cat(features, dim=1))
            return self.update(torch.cat((self.embed(centers), total), 1))
        scalar = self.layer.mix_scalars(torch.cat(features, 1)) + scalar
        if self.final:
            return self.readout(scalar) * self.scale + self.shift + self.offset[centers, None]
        result = self.layer.mix_irreps(torch.cat(updates, 1))
        if self.residual:
            result = result + tensor[:n]
        return torch.cat((initial[:n], scalar, result), 1)


class Prophet(ReceiverLayers):
    """Local Prophet energy with multiple neighborhood radii."""

    name = "prophet"
    packages = ("prophet-mlip",)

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
    ):
        super().__init__(checkpoint, device=device, tile=tile, row_batch=row_batch, engine=engine)
        with model_source(
            checkpoint, self.name, sha256=sha256, trust_checkpoint=trust_checkpoint
        ) as (source, self.sha256):
            from e3nn import o3
            from prophet.model import Prophet as Network
            from prophet.model import ProphetBlock, TPConvolution

            if version("prophet-mlip") != "0.1.0" or version("e3nn") != "0.6.0":
                raise ValueError("requires prophet-mlip 0.1.0 and e3nn 0.6.0")
            model = restore(source, _construct, migrate=_angular)
            if (
                type(model) is not Network
                or model.model_name not in ("prophet", "prophet-06")
                or not model.layers
                or not model.cutoffs
                or any(type(r) not in (int, float) or not (0 < r < math.inf) for r in model.cutoffs)
                or any(
                    type(layer) is not ProphetBlock
                    or list(layer.cutoffs) != list(model.cutoffs)
                    or len(layer.tpconv) != len(model.cutoffs)
                    or any(
                        type(conv) is not TPConvolution or conv.kernel or conv.index_weights
                        for conv in layer.tpconv
                    )
                    for layer in model.layers
                )
            ):
                raise ValueError("requires unfused local Prophet layers")
            elements = _numbers(getattr(model, "atomic_numbers", None))
            if len(elements) != model.n_species:
                raise ValueError("inconsistent Prophet species count")
            self.species = {z: i for i, z in enumerate(elements)}
            self.cutoff = float(max(model.cutoffs))
            self.radial_cutoffs = sorted(set(model.cutoffs) - {self.cutoff})
            # The initial radial aggregation also connects neighboring sites.
            self.depth = len(model.layers) + 1
            self._prepare(model)
            angular = (
                o3.SphericalHarmonics(
                    o3.Irreps.spherical_harmonics(model.lmax),
                    normalize=True,
                    normalization="component",
                )
                .eval()
                .double()
                .to(self.device)
            )
            self.embedding = model.node_z_emb_fn1
            self.steps = [_ProphetLayer(model, k, angular).eval() for k in range(self.depth)]

    def _details(self):
        return {
            "model": PROPHET.get(self.sha256, self.model.model_name),
            "radial_cutoffs_A": self.radial_cutoffs,
            "interaction_layers": self.depth - 1,
        }

    def reference(self, atoms):
        from prophet.graph import dict_to_pytorch_geometric, preprocess_graph

        # Preserve the native preprocessing, including its shift sign, but
        # bypass its float32 position and lattice copies for the FP64 check.
        data = preprocess_graph(atoms, self.species, self.cutoff)
        graph = dict_to_pytorch_geometric(data).to(self.device)
        x = torch.tensor(atoms.positions, device=self.device, requires_grad=True)
        cell = x.new_tensor(atoms.cell.array)[None]
        with default_dtype(torch.float64):
            energies, _, _ = self.model(
                graph.x,
                x,
                graph.edge_attr.double(),
                graph.edge_index,
                cell,
                graph.n_node,
                graph.n_edge,
                torch.zeros_like(graph.x),
            )
        return energies.sum(), x
