"""Independent native energies and total-energy Hessian rows.

This module uses upstream model forward calls and ASE tuple walks. It has
no imports from the image builder, its planner or the phonon solver.
"""

from contextlib import contextmanager

import numpy as np
import torch
from ase.neighborlist import neighbor_list


@contextmanager
def _retain(wrapper):
    # The native force wrapper normally consumes the graph. Retain the
    # scalar energy graph without training the energy network itself.
    old = wrapper.training
    try:
        wrapper.training = True
        yield
    finally:
        wrapper.training = old


def mace_energy(net, atoms, *, head=None):
    from mace import data
    from mace.tools import AtomicNumberTable, torch_geometric
    from mace.tools.torch_tools import default_dtype

    heads = getattr(net, "heads", ["Default"])
    with default_dtype(torch.float64):
        graph = data.AtomicData.from_config(
            data.config_from_atoms(atoms, head_name=heads[0] if head is None else head),
            z_table=AtomicNumberTable(net.atomic_numbers.tolist()),
            heads=heads,
            cutoff=float(net.r_max),
        )
        batch = torch_geometric.batch.Batch.from_data_list([graph]).to(net.atomic_numbers.device)
        graph = batch.to_dict()
        x = graph["positions"].requires_grad_()
        energy = net(graph, compute_force=False)["energy"].sum()
    return energy, x


def nequip_energy(net, atoms, *, species_map=None, legacy=False):
    from nequip.data import AtomicDataDict as keys
    from nequip.data import from_ase
    from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform
    from nequip.nn.embedding.utils import cutoff_str_to_fulldict
    from nequip.utils.dtype import torch_default_dtype

    with torch_default_dtype(torch.float64):
        graph = from_ase(atoms)
        graph = ChemicalSpeciesToAtomTypeMapper(
            model_type_names=net.type_names,
            chemical_species_to_atom_type_map=species_map,
        )(graph)
        graph = NeighborListTransform(
            r_max=float(net.metadata["r_max"]),
            backend="ase",
            type_names=net.type_names,
            per_edge_type_cutoff=cutoff_str_to_fulldict(
                net.metadata.get("per_edge_type_cutoff"), net.type_names
            ),
        )(graph)
        device = next(net.parameters()).device
        graph = {k: v.to(device) for k, v in graph.items()}
        x = graph[keys.POSITIONS_KEY].requires_grad_()
        if legacy:
            # Run the entire deployed script, including its output scaling.
            # Only the derivative wrapper needs to retain the energy graph.
            wrapper = net
            for kind in ("GraphModel", "RescaleOutput"):
                if wrapper.original_name == kind:
                    wrapper = wrapper.model
            if wrapper.original_name == "SequentialGraphNetwork":
                output = net(graph)
            else:
                with _retain(wrapper):
                    output = net(graph)
        else:
            with _retain(net.model):
                output = net(graph)
        if any(v.is_floating_point() and v.dtype != torch.float64 for v in output.values()):
            raise ValueError("non-FP64 field in native NequIP graph")
        energy = output[keys.TOTAL_ENERGY_KEY].sum()
    return energy, x


def sevennet_energy(net, atoms, *, modal=None):
    from sevenn import _keys as keys
    from sevenn.atom_graph_data import AtomGraphData
    from sevenn.nn.edge_embedding import EdgePreprocess
    from sevenn.train.dataload import unlabeled_atoms_to_graph

    # SevenNet's inference graph stores constant bond vectors. Recompute
    # them from differentiable coordinates with SevenNet's deploy layer.
    arrays = unlabeled_atoms_to_graph(atoms, net.cutoff, with_shift=True)
    tensors = {k: torch.from_numpy(v) for k, v in arrays.items() if isinstance(v, np.ndarray)}
    tensors[keys.CELL_SHIFT] = tensors[keys.CELL_SHIFT].double()
    tensors[keys.BATCH] = torch.zeros(len(atoms), dtype=torch.long)
    graph = AtomGraphData(**tensors).to(next(net.parameters()).device)
    if modal is not None:
        graph[keys.DATA_MODALITY] = modal
    x = graph[keys.POS].requires_grad_()
    edge = EdgePreprocess(is_stress=False)
    edge._is_batch_data = False
    graph = edge(graph)

    def promote(module, args, data):
        # Native one-hot outputs are explicitly cast to FP32. The values
        # are exact, but the first linear map requires a matching dtype.
        for key in (keys.NODE_FEATURE, keys.NODE_ATTR, keys.MODAL_ATTR):
            if key in data:
                data[key] = data[key].double()
        return data

    with net.onehot_idx_to_onehot.register_forward_hook(promote), _retain(net.force_output):
        output = net(graph)
    return output[keys.PRED_TOTAL_ENERGY].sum(), x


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
        batch = Batch.from_data_list([graph]).to(next(net.parameters()).device)
        x = batch.positions.requires_grad_()
        energy = net(batch)["energy"].sum()
    return energy, x


def direct(energy_fn, atoms, repeats):
    """Take central rows of d²E for a genuine periodic supercell, all sites active."""
    expanded = atoms.repeat(repeats)
    offsets = np.indices(repeats).reshape(3, -1).T
    n = len(atoms)
    np.testing.assert_allclose(
        expanded.positions.reshape(-1, n, 3),
        atoms.positions + (offsets @ atoms.cell.array)[:, None],
        atol=1e-12,
        rtol=0,
    )
    return _derivatives(energy_fn, expanded, n)


def skew_cell(energy_fn, atoms, normal, p):
    """Original energy in the p-cell repeat with n·R = 0 mod p as its lattice."""
    from ase.geometry import minkowski_reduce

    pivot = np.flatnonzero(normal)[0]
    if normal[pivot] != 1:
        raise ValueError("expected a normalized plane normal")
    # Lattice basis p e_pivot and e_k - normal[k] e_pivot for k != pivot.
    basis = np.eye(3, dtype=int)
    basis[:, pivot] = -normal
    basis[pivot, pivot] = p
    repeats = np.ones(3, dtype=int)
    repeats[pivot] = p
    # Representatives t e_pivot are already ordered by residue t.
    expanded = atoms.repeat(repeats)
    reduced, _ = minkowski_reduce(basis @ atoms.cell.array)
    expanded.set_cell(reduced, scale_atoms=False)
    return _derivatives(energy_fn, expanded, len(atoms))


@torch.enable_grad()
def _derivatives(energy_fn, expanded, n):
    copies = len(expanded) // n
    energy, x = energy_fn(expanded)
    if energy.dtype != torch.float64 or x.dtype != torch.float64:
        raise ValueError("native comparison requires FP64 positions and energy")
    np.testing.assert_array_equal(x.detach().cpu().numpy(), expanded.positions)
    (g,) = torch.autograd.grad(energy, x, create_graph=True)
    # The gradient of a purely affine energy can be a constant tensor.
    # Add the zero after taking the first gradient so a disconnected
    # native energy still fails this independent comparison.
    g = g + x * 0
    rows = [
        torch.autograd.grad(value, x, retain_graph=k + 1 < n * 3)[0].cpu().numpy()
        for k, value in enumerate(g[:n].flatten())
    ]
    return (
        energy.item() / copies,
        -g.detach().cpu().numpy()[:n],
        np.stack(rows).reshape(n, 3, copies, n, 3),
    )


def candidates(atoms, cutoff, depth, pair_limits=None):
    """Bound the Hessian independently with ASE edges and literal tuple walks.

    From input i go up to L steps to possible centers using reversed edges,
    then down to all their inputs. Separate legs matter for directed cutoffs.
    """
    a, b, shift, dist = neighbor_list("ijSd", atoms, cutoff)
    incoming = [[] for _ in atoms]
    outgoing = [[] for _ in atoms]
    for i, j, r, d in zip(a, b, shift, dist, strict=True):
        if pair_limits is not None and d >= pair_limits[i, j]:
            continue
        incoming[i].append((int(j), *map(int, r)))
        outgoing[j].append((int(i), *map(int, -r)))

    def walk(start, graph):
        reached = set(start)
        frontier = reached
        for _ in range(depth):
            frontier = {
                (j, x + p, y + q, z + r) for k, x, y, z in frontier for j, p, q, r in graph[k]
            } - reached
            reached.update(frontier)
            if not frontier:
                break
        return reached

    pairs = {}
    for i in range(len(atoms)):
        centers = walk({(i, 0, 0, 0)}, outgoing)
        for j, x, y, z in walk(centers, incoming):
            pairs.setdefault((i, j), []).append((x, y, z))
    return pairs


def residue_table(pairs, repeats):
    """Every possible input pair must have a unique image per residue."""
    table = {}
    for (i, j), images in pairs.items():
        slots = np.ravel_multi_index(np.mod(images, repeats).T, repeats)
        for image, slot in zip(images, slots, strict=True):
            key = i, j, int(slot)
            if key in table:
                raise ValueError(f"alias for pair {(i, j)} in {repeats}")
            table[key] = image
    return table


def labels(atoms, cutoff, depth, repeats):
    return residue_table(candidates(atoms, cutoff, depth), repeats)


def periodic_edges(atoms, cutoff, device, pair_cutoffs=None, *, shifts=False):
    """Independent ASE edges for native models that need an explicit periodic list."""
    i, j, shift, d = neighbor_list("ijSd", atoms, cutoff)
    if pair_cutoffs is not None:
        keep = d < pair_cutoffs[atoms.numbers[i], atoms.numbers[j]]
        i, j, shift = i[keep], j[keep], shift[keep]
    x = torch.tensor(atoms.positions, device=device, requires_grad=True)
    numbers = torch.tensor(atoms.numbers, device=device, dtype=torch.long)
    edge = torch.tensor(np.stack([i, j]), device=device, dtype=torch.long)
    vectors = x[edge[1]] + x.new_tensor(shift @ atoms.cell.array) - x[edge[0]]
    if shifts:
        return x, numbers, edge, vectors, shift
    return x, numbers, edge, vectors
