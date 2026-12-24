"""Lift directed atom edges to undirected bonds and ordered angle pairs."""

import numpy as np
import torch


def _pair_edges(links, shifts):
    """Match (i,j,S) with (j,i,-S), including periodic self-images.

    A lifted input graph already has distinct vertices for distinct images.
    The native periodic reference provides integer shifts instead.
    """
    i, j = links
    if shifts is None:
        labels = np.sort(links.T, axis=1)
        reverse = i > j
    else:
        self_image = i == j
        axis = np.argmax(shifts != 0, axis=1)
        negative = shifts[np.arange(len(i)), axis] < 0
        reverse = (i > j) | (self_image & negative)
        oriented = np.where(reverse[:, None], -shifts, shifts)
        labels = np.column_stack((np.minimum(i, j), np.maximum(i, j), oriented))
    _, first, inverse, counts = np.unique(
        labels,
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    inverse = inverse.reshape(-1)
    if np.any(counts != 2) or np.any(np.bincount(inverse[reverse], minlength=len(first)) != 1):
        raise ValueError("bond energies require a bidirectional graph with distinct images")
    return first, inverse


def _angles(links, short):
    """Enumerate ordered pairs of distinct short edges with a common center."""
    selected = np.flatnonzero(short)
    centers = links[0, selected]
    unsorted = np.any(centers[1:] < centers[:-1])
    if unsorted:
        order = centers.argsort(kind="stable")
        selected, centers = selected[order], centers[order]
    starts = np.flatnonzero(np.r_[True, centers[1:] != centers[:-1]])
    sizes = np.diff(np.r_[starts, len(selected)])
    n = sizes * (sizes - 1)
    local = np.arange(sum(n)) - np.repeat(np.cumsum(n) - n, n)
    width = np.repeat(sizes - 1, n)
    offsets = np.repeat(starts, n)
    left, right = np.divmod(local, width)
    pairs = np.stack((selected[offsets + left], selected[offsets + right + (right >= left)]))
    # Some native modules recover the first edge via repeat_interleave.
    return pairs[:, pairs[0].argsort(kind="stable")] if unsorted else pairs


def bond_inputs(links, vectors, cutoff, shifts=None):
    first, inverse = _pair_edges(links, shifts)
    short = vectors.detach().norm(dim=1).cpu().numpy() < cutoff
    angles = _angles(links, short)
    return tuple(
        torch.as_tensor(x, device=vectors.device, dtype=torch.long)
        for x in (first, inverse, angles)
    )


def bond_gap(crystal, support, gap, cutoff):
    if any(not len(group) for group in support.edges):
        raise ValueError("bond energy requires a neighbor for each atom")
    r = crystal.positions[support.src] - crystal.positions[support.dst] - support.S @ crystal.cell
    gap = float(np.min(np.abs(np.linalg.norm(r, axis=1) - cutoff), initial=gap))
    if gap <= 1e-8:
        raise ValueError("neighbor at the angle graph bond cutoff")
    return gap
