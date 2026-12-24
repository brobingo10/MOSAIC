"""MatterSim M3Gnet with directed edge states and short three-body interactions."""

from importlib.metadata import version

import torch
from torch import Tensor, nn

from ._bonds import bond_gap, bond_inputs
from ._trained import TrainedBackend, default_dtype, model_source
from ._weights import restore
from .checkpoints import MATTERSIM


class _MatterEnergy(nn.Module):
    """Evaluate unchanged M3Gnet blocks from explicit FP64 bond vectors."""

    def __init__(self, net):
        super().__init__()
        self.rbf, self.sbf = net.rbf, net.sbf
        self.max_z = net.max_z
        self.atom_embedding = net.atom_embedding
        self.edge_encoder = net.edge_encoder
        self.graph_conv = net.graph_conv
        self.final = net.final
        self.normalizer = net.normalizer

    def forward(
        self,
        numbers: Tensor,
        edges: Tensor,
        vectors: Tensor,
        representatives: Tensor,
        inverse: Tensor,
        angles: Tensor,
    ) -> Tensor:
        # This model keeps one state per *directed* edge. Only the ordered
        # angle pairs of the common bond contract are required.
        lengths = vectors.norm(p=2, dim=1)
        left, right = angles[0], angles[1]
        cosine = (vectors[left] * vectors[right]).sum(1) / (lengths[left] * lengths[right])
        theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
        basis = self.sbf(lengths[right], theta)
        radial = self.rbf(lengths)
        h = self.atom_embedding(torch.nn.functional.one_hot(numbers, self.max_z + 1).double())
        b = self.edge_encoder(radial)
        count = torch.bincount(left, minlength=len(vectors))
        n = numbers.new_full((1,), len(numbers))
        m = numbers.new_full((1,), len(vectors))
        triples = angles.T.contiguous()
        for layer in self.graph_conv:
            h, b = layer(h, b, radial, edges, basis, triples, lengths[:, None], m, count, n)
        return self.normalizer(self.final(h).flatten(), numbers)


class MatterSim(TrainedBackend):
    name = "mattersim"
    packages = ("mattersim", "torch-geometric", "torch-runstats")
    dependencies = ()
    graph_only = True
    field_program = "mattersim"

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
            if version("mattersim") != "1.1.2":
                raise ValueError("requires mattersim 1.1.2")
            from mattersim.forcefield.m3gnet.m3gnet import M3Gnet
            from mattersim.forcefield.m3gnet.modules import MainBlock
            from mattersim.forcefield.m3gnet.scaling import AtomScaling

            def construct(config, state):
                if not {"cutoff", "threebody_cutoff"} <= config.keys():
                    raise ValueError("MatterSim requires both trained graph cutoffs")
                return M3Gnet(**dict(config, device="cpu"))

            with default_dtype(torch.float32):
                net = restore(source, construct)
        if type(net) is not M3Gnet or type(net.normalizer) is not AtomScaling:
            raise ValueError("requires a native MatterSim M3Gnet with elemental scaling")
        config = net.model_args
        self.depth = len(net.graph_conv)
        self.cutoff = float(config["cutoff"])
        self.angle_cutoff = float(config["threebody_cutoff"])
        if (
            self.depth != config["num_blocks"]
            or not 0 < self.angle_cutoff <= self.cutoff
            or abs(float(net.rbf.r_max) - self.cutoff) > 1e-6
            or float(net.sbf.cutoff) != self.cutoff
            or not 1 <= net.sbf.max_l <= 4
            or not 1 <= net.sbf.max_n <= 4
            or any(
                type(layer) is not MainBlock
                or layer.three_body.threebody_cutoff != self.angle_cutoff
                for layer in net.graph_conv
            )
        ):
            raise ValueError("inconsistent MatterSim block or basis configuration")
        # The upstream angular expansion stores a plain CPU tensor. Keep its
        # actual constructor values and move it with the rest of the model.
        coef = net.sbf.coef
        del net.sbf.coef
        net.sbf.register_buffer("coef", coef, persistent=False)
        self.species = {z: z for z in range(1, net.max_z + 1)}
        self._prepare(net)

    def _details(self):
        return {
            "model": MATTERSIM.get(self.sha256, "MatterSim M3Gnet"),
            "bond_cutoff_A": self.angle_cutoff,
            "readout": "atomic sum",
        }

    def _support(self, crystal):
        support, gap = super()._support(crystal)
        return support, bond_gap(crystal, support, gap, self.angle_cutoff)

    def _site_energies(self, types, edges, vectors, graph):
        bonds = bond_inputs(graph.links, vectors, self.angle_cutoff)
        return self._evaluate(types, edges, vectors, *bonds)[: graph.roots]

    def _evaluate(self, types, edges, vectors, *bonds):
        return _MatterEnergy(self.model)(types, edges, vectors, *bonds)

    def reference(self, atoms):
        """Use native periodic triplet enumeration and the original total-energy forward."""
        from mattersim.datasets.utils.convertor import GraphConvertor
        from torch.overrides import TorchFunctionMode

        class GeometryDtype(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                # The two explicit .float() calls in M3Gnet.forward and
                # one_hot_atoms would mix FP32 with the promoted parameters.
                if func is torch.Tensor.float:
                    return args[0].double()
                return func(*args, **(kwargs or {}))

        cell = atoms.copy()
        converter = GraphConvertor(twobody_cutoff=self.cutoff, threebody_cutoff=self.angle_cutoff)
        g = converter.convert(cell).to(self.device)
        with default_dtype(torch.float64):
            x = torch.tensor(atoms.positions, device=self.device, requires_grad=True)
            # The graph converter wraps the input basis. Account for its
            # integer offsets while differentiating the original positions.
            wrap = cell.get_scaled_positions(wrap=False) - atoms.get_scaled_positions(wrap=False)
            change = x.new_tensor(wrap.round())
            edge = g.edge_index
            shift = g.pbc_offsets.double() + change[edge[1]] - change[edge[0]]
            inputs = dict(
                g.to_dict(),
                atom_pos=x,
                cell=x.new_tensor(atoms.cell.array)[None],
                pbc_offsets=shift,
                batch=edge.new_zeros((len(atoms),)),
                num_graphs=1,
            )
            for name in ("num_atoms", "num_bonds", "num_three_body"):
                inputs[name] = torch.tensor([inputs[name]], dtype=torch.long, device=self.device)
            with GeometryDtype():
                energy = self.model(inputs).sum()
        return energy, x
