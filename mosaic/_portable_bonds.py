"""TorchScript adapters for CHGNet's joint atom, bond and angle updates.

The saved program accepts an explicit line graph, preserving both ends
of each undirected bond and the order of the two legs of every angle.
"""

from copy import deepcopy

import torch
from torch import Tensor, nn


class _Basis(nn.Module):
    """Energy-only radial features without an optional tuple return."""

    def __init__(self, layer):
        super().__init__()
        self.register_buffer("frequencies", layer.frequencies)
        self.scale = float(layer.norm_const)
        self.inverse = float(layer.inv_cutoff)
        self.window = layer.smooth_cutoff

    def forward(self, length: Tensor) -> Tensor:
        r = length[:, None]
        features = self.scale * torch.sin(self.frequencies * (r * self.inverse)) / r
        return features if self.window is None else features * self.window(r)


class _Update(nn.Module):
    """The two convolution types use the same weighted sum and residual."""

    def __init__(self, layer, kind):
        super().__init__()
        self.message = getattr(layer, "twoBody_" + kind)
        self.project = layer.mlp_out if layer.use_mlp_out else nn.Identity()
        self.norm = getattr(layer, kind + "_norm") or nn.Identity()
        self.skip = layer.resnet

    def forward(self, h: Tensor, features: Tensor, weights: Tensor, owners: Tensor) -> Tensor:
        msg = self.message(features) * weights
        dh = self.project(msg.new_zeros((len(h), msg.size(1))).index_add(0, owners, msg))
        return self.norm(h + dh if self.skip else dh)


class _Layer(nn.Module):
    def __init__(self, net, k):
        super().__init__()
        self.atom = _Update(net.atom_conv_layers[k], "atom")
        bond = net.bond_conv_layers[k] if k < len(net.bond_conv_layers) else None
        self.bond = _Update(bond, "bond") if bond is not None else None
        self.angle = net.angle_layers[k] if bond is not None else None

    def forward(
        self,
        h: Tensor,
        b: Tensor,
        a: Tensor,
        atom_weight: Tensor,
        bond_weight: Tensor,
        edge: Tensor,
        inverse: Tensor,
        line: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        features = torch.cat((h[edge[0]], b[inverse], h[edge[1]]), dim=1)
        h = self.atom(h, features, atom_weight, edge[0])
        if self.bond is not None and len(line) != 0:
            i, j = line[:, 1], line[:, 2]
            features = torch.cat((b[i], b[j], a, h[line[:, 0]]), dim=1)
            b = self.bond(b, features, bond_weight, i)
            if self.angle is not None:
                a = self.angle(h, b, a, line)
        return h, b, a


class _BondEnergy(nn.Module):
    def __init__(self, net):
        super().__init__()
        radial = net.bond_basis_expansion
        self.atom_basis = _Basis(radial.rbf_expansion_ag)
        self.bond_basis = _Basis(radial.rbf_expansion_bg)
        self.register_buffer("orders", net.angle_basis_expansion.fourier_expansion.frequencies)
        self.atom_embedding = net.atom_embedding
        self.bond_embedding = net.bond_embedding
        self.angle_embedding = net.angle_embedding
        self.atom_weights = net.bond_weights_ag
        self.bond_weights = net.bond_weights_bg
        self.layers = nn.ModuleList([_Layer(net, k) for k in range(net.n_conv)])
        self.norm = net.readout_norm or nn.Identity()
        self.readout = net.mlp
        comp = net.composition_model
        self.register_buffer("offsets", None if comp is None else comp.fc.weight[0])

    def forward(
        self,
        numbers: Tensor,
        edges: Tensor,
        vectors: Tensor,
        representatives: Tensor,
        inverse: Tensor,
        angles: Tensor,
    ) -> Tensor:
        length = torch.linalg.vector_norm(vectors, dim=1)
        direction = vectors / length[:, None]
        length = length[representatives]
        radial = self.atom_basis(length)
        h = self.atom_embedding(numbers - 1)
        b = self.bond_embedding(radial)
        atom_weight = self.atom_weights(radial)[inverse]
        weights = self.bond_weights(self.bond_basis(length))

        i, j = angles[0], angles[1]
        line = torch.stack((edges[0, i], inverse[i], inverse[j]), 1)
        bond_weight = weights[line[:, 1]] * weights[line[:, 2]]
        cosine = (direction[i] * direction[j]).sum(1) * (1.0 - 1.0e-6)
        phase = torch.acos(cosine)[:, None] * self.orders
        basis = torch.cat(
            (phase.new_full((len(i), 1), 2.0**-0.5), torch.sin(phase), torch.cos(phase)),
            1,
        )
        a = self.angle_embedding(basis / (torch.pi**0.5))
        for layer in self.layers:
            h, b, a = layer(h, b, a, atom_weight, bond_weight, edges, inverse, line)
        energy = self.readout(self.norm(h)).flatten()
        if self.offsets is not None:
            energy = energy + self.offsets[numbers - 1]
        return energy


def bond_program(net):
    energy = _BondEnergy(deepcopy(net)).cpu().eval()
    # Some upstream constructors set p to the integer 0, which TorchScript
    # rejects even in evaluation mode.
    for layer in energy.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = float(layer.p)
    return torch.jit.script(energy)
