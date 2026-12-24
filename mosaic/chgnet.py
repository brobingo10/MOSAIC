"""CHGNet joint atom, undirected bond and ordered angle energy networks."""

from contextlib import nullcontext
from importlib.metadata import version

import torch

from ._bonds import bond_gap, bond_inputs
from ._trained import TrainedBackend, default_dtype, model_source
from ._weights import restore
from .checkpoints import CHGNET


class CHGNet(TrainedBackend):
    """CHGNet with additive per-site readout and an optional linear AtomRef."""

    name = "chgnet"
    packages = ("chgnet",)
    dependencies = ()
    graph_only = True
    field_program = "chgnet"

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
            if version("chgnet") != "0.4.2":
                raise ValueError("requires chgnet 0.4.2")
            from chgnet.model.composition_model import AtomRef
            from chgnet.model.model import CHGNet as Native

            def construct(config, state):
                # Older checkpoints predate this constructor option. A
                # fitted projection bias requires the corresponding layer.
                if "mlp_out_bias" not in config and any(
                    k.endswith(".mlp_out.layers.1.bias") for k in state
                ):
                    config["mlp_out_bias"] = True
                    source.conversion["mlp_out_bias"] = True
                return Native(**config)

            with default_dtype(torch.float32):
                net = restore(source, construct)
        if type(net) is not Native or not net.mlp_first or net.read_out_type != "sum":
            raise ValueError("requires a local CHGNet with additive mlp_first readout")
        comp = net.composition_model
        if comp is not None and (
            type(comp) is not AtomRef or not comp.fitted or comp.is_intensive != net.is_intensive
        ):
            raise ValueError("expected a fitted elemental CHGNet AtomRef or no composition model")
        self.depth = len(net.atom_conv_layers)
        self.cutoff = float(net.graph_converter.atom_graph_cutoff)
        self.angle_cutoff = float(net.graph_converter.bond_graph_cutoff)
        if (
            not 0 < self.angle_cutoff <= self.cutoff
            or self.depth != net.n_conv
            or len(net.angle_layers) != self.depth - 1
            or len(net.bond_conv_layers) != self.depth - 1
        ):
            raise ValueError("invalid CHGNet graph cutoffs or message passing depth")
        count = net.atom_embedding.embedding.num_embeddings
        self.species = {z: z for z in range(1, count + 1)}
        self._prepare(net)

    def _details(self):
        return {
            "model": CHGNET.get(self.sha256, "CHGNet"),
            "bond_cutoff_A": self.angle_cutoff,
            "readout": "mlp_first",
            "native_intensive": self.model.is_intensive,
            "bond_updates": sum(m is not None for m in self.model.bond_conv_layers),
            "angle_updates": sum(m is not None for m in self.model.angle_layers),
        }

    def _support(self, crystal):
        support, gap = super()._support(crystal)
        return support, bond_gap(crystal, support, gap, self.angle_cutoff)

    def _site_energies(self, types, edges, vectors, graph):
        bonds = bond_inputs(graph.links, vectors, self.angle_cutoff)
        return self._evaluate(types, edges, vectors, *bonds)[: graph.roots]

    def _evaluate(self, types, edges, vectors, first, inverse, angles):
        from chgnet.model.model import BatchedGraph

        net = self.model
        i, j = angles
        pairs = torch.stack((edges[0, i], inverse[i], inverse[j]), 1)
        atom, bond, directions = net.bond_basis_expansion(
            center=torch.zeros_like(vectors),
            neighbor=vectors,
            undirected2directed=first,
            image=torch.zeros_like(vectors),
            lattice=torch.eye(3, device=types.device),
        )
        angles = net.angle_basis_expansion(directions[i], directions[j])
        batch = BatchedGraph(
            atomic_numbers=types,
            bond_bases_ag=atom,
            bond_bases_bg=bond,
            angle_bases=angles,
            batched_atom_graph=edges.T,
            batched_bond_graph=pairs,
            atom_owners=torch.zeros_like(types),
            directed2undirected=inverse,
            atom_positions=[],
            strains=[],
            volumes=[],
        )
        # The native site energies precede pooling and division by N. The
        # linear composition term contributes once per atom in total eV.
        values = net._compute(batch, return_site_energies=True)["site_energies"][0]
        if net.composition_model is not None:
            values = values + net.composition_model.fc.weight[0, types - 1]
        return values

    def reference(self, atoms):
        """Use CHGNet's own periodic bond pairing, line graph and total energy."""
        from pymatgen.core import Structure

        net = self.model
        with default_dtype(torch.float64):
            structure = Structure(
                atoms.cell.array, atoms.numbers, atoms.positions, coords_are_cartesian=True
            )
            graph = net.graph_converter(structure).to(self.device)
            # Replace coordinates *before* the energy forward. Upstream
            # conversion makes float32 geometry, which cannot be recovered
            # by promoting that rounded tensor.
            x = torch.tensor(atoms.positions, device=self.device, requires_grad=True)
            graph.lattice = x.new_tensor(atoms.cell.array)
            graph.atom_frac_coord = x @ torch.linalg.inv(graph.lattice)
            graph.neighbor_image = graph.neighbor_image.double()
            hook = nullcontext()
            comp = net.composition_model
            if comp is not None:
                # AtomRef ends its histogram in .float(). Rebuild the very
                # same counts/normalization directly in FP64 for its Linear.
                hist = torch.bincount(graph.atomic_number - 1, minlength=comp.max_num_elements)
                inputs = hist[None].double() / (len(atoms) if comp.is_intensive else 1)
                hook = comp.fc.register_forward_pre_hook(lambda module, args: (inputs,))
            with hook:
                e = net([graph], task="e")["e"].sum()
            return e * (len(atoms) if net.is_intensive else 1), x
