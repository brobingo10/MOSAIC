"""Translation-resolved forward tangents and reverse adjoint variations.

Each field has a fixed number of rows per primitive cell. A row can be
attached to an atom, an undirected bond, a directed triplet, etc. A local
operation reads translated rows, applies a row-wise function and sums the
rows into a new field. Only gathers cross cell boundaries.

Partial derivatives of the row functions are computed once per primitive
row. Store feature derivatives on the exact sets of reachable input images.
The forward/reverse sweeps never construct an image-by-image Hessian of an
intermediate feature vector.
"""

import numpy as np
import torch

from ._images import ImageAccumulator
from .ifc import IFCs


class _Field:
    def __init__(self, value, images):
        self.value = value
        self.images = images
        self.uses = 0
        self.back = None
        self.delta = self.variation = None

    def rows(self, index=None, shift=None):
        """Input of a row function, in the frame of its output field."""
        if index is None:
            index = np.arange(len(self.value))
        offsets = np.zeros(len(index), dtype=np.int64) if shift is None else shift
        return self, index, offsets

    def buffer(self, name):
        values = getattr(self, name)
        if values is None:
            labels = self.images if name == "delta" else self.back
            # Index zero is a permanent padding slot. All its inputs are zero.
            values = self.value.new_zeros((1 + sum(map(len, labels)), 3, self.value.size(1)))
            setattr(self, name, values)
        return values


def _union(rows):
    if len(rows) == 1:
        return rows[0]
    if not rows:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(rows))


def _reduce(size, indices, values):
    rows = [[] for _ in range(size)]
    for i, labels in zip(indices, values, strict=True):
        rows[i].append(labels)
    return [_union(parts) for parts in rows]


def _starts(labels):
    return np.cumsum([1] + list(map(len, labels[:-1])))


def _addresses(domain, index, shifted, offset, width, device, *, gather=False):
    """Map the image labels of each message to its source or destination.

    For a forward gather, a missing input in a union contributes zero.
    Otherwise every label must have a destination.
    """
    result = np.zeros((len(index), width), dtype=np.int64)
    starts = _starts(domain)
    for e, i in enumerate(index):
        src, dest = domain[i], shifted[e]
        if gather:
            indices = np.searchsorted(dest, src + offset[e])
            result[e, indices] = starts[i] + np.arange(len(src))
        else:
            keys = dest - offset[e]
            indices = np.searchsorted(src, keys)
            if not np.array_equal(src[indices], keys):
                raise RuntimeError("missing image in field scatter")
            result[e, : len(dest)] = starts[i] + indices
    return torch.as_tensor(result, device=device)


def _gradient(y, x, adj):
    """Row pullback with a differentiable copy of the incoming adjoint."""
    a = adj.detach().requires_grad_()
    anchor = 0 * (x.square().sum() + x.sum() * a.sum())
    (g,) = torch.autograd.grad((a * y).sum() + anchor, x, create_graph=True)
    return g, a


def _directions(y, x, adj):
    """Return a batched map taking each row's tangents to H dx and J dx."""
    g, a = _gradient(y, x, adj)

    def pull(seed):
        return torch.autograd.grad(g, (x, a), seed, retain_graph=True)

    return torch.vmap(pull, in_dims=1, out_dims=(1, 1))


def _partials(y, x, adj, batch):
    """Independent-row Jacobian and adjoint-contracted Hessian in feature space."""
    g, a = _gradient(y, x, adj)
    g = g.sum(0)
    width = len(g)
    if x.is_cuda and width <= 6:
        # A shared scripted angular basis can already have a cached CUDA
        # backward which needs concrete storage. At most two bond vectors
        # are involved in these partials, so use ordinary seeds.
        result = [
            torch.autograd.grad(v, (x, a), retain_graph=k + 1 < width) for k, v in enumerate(g)
        ]
        h, j = zip(*result, strict=True)
        return torch.stack(j, 1), torch.stack(h, 1)
    curvature = x.new_empty((len(x), width, width))
    jacobian = x.new_empty((len(x), width, y.size(1)))
    for start in range(0, width, batch):
        stop = min(width, start + batch)
        seeds = x.new_zeros((stop - start, width))
        seeds.diagonal(offset=start).fill_(1)

        def pull(seed, keep=stop < width):
            return torch.autograd.grad(g, (x, a), seed, retain_graph=keep)

        h, j = torch.vmap(pull)(seeds)
        curvature[:, start:stop] = h.transpose(0, 1)
        jacobian[:, start:stop] = j.transpose(0, 1)
    return jacobian, curvature


class _Operation:
    def __init__(self, inputs, dst, output, x, y):
        self.inputs, self.dst = inputs, dst
        self.output = output
        self.x, self.y = x, y
        self.widths = [a.value.size(1) for a, _, _ in inputs]
        for a, index, _ in inputs:
            a.uses += len(index)
        self.images = [
            _union([a.images[i[k]] + s[k] for a, i, s in inputs]) for k in range(len(dst))
        ]
        output.images = _reduce(len(output.value), dst, self.images)

    def reverse_images(self):
        # A downstream adjoint variation sees all its own translated inputs
        # and upstream variations. Move both back to each argument's frame.
        y = self.output
        width = max(map(len, y.images), default=0)
        self.project = y.value.size(1) >= 16 and (
            3 * width <= self.x.size(1)
            or (y.uses > 2 * len(y.value) and 3 * width <= 64 * self.x.size(1))
        )
        domain = self.images if self.project else [y.back[k] for k in self.dst]
        for arg, rows, shift in self.inputs:
            labels = [d - s for d, s in zip(domain, shift, strict=True)]
            for i, values in enumerate(_reduce(len(arg.value), rows, labels)):
                if len(values):
                    arg.back[i] = np.union1d(arg.back[i], values)

    def _tiles(self, labels, forward, tile, *, joint=False):
        """Chunk the contraction independently of the derivative support."""
        width = max(map(len, labels), default=0)
        if not width:
            return
        device = self.x.device
        size = self.x.size(1) + self.y.size(1)
        # Bound temporary gathered feature storage as well as label maps.
        group = (
            len(labels)
            if joint
            else max(1, min(2**21 // width, 2**22 // (3 * min(width, tile) * size)))
        )
        for first in range(0, len(labels), group):
            rows = slice(first, min(first + group, len(labels)))
            keys = labels[rows]
            m = max(map(len, keys))
            if not m:
                continue
            target = self.dst[rows]
            mapping = _addresses(
                self.output.images if forward else self.output.back,
                target,
                keys,
                np.zeros(len(target), dtype=np.int64),
                m,
                device,
            )
            if forward:
                local = [
                    _addresses(a.back, i[rows], keys, s[rows], m, device) for a, i, s in self.inputs
                ]
            source = [
                _addresses(
                    a.images if forward else a.back,
                    i[rows],
                    keys,
                    s[rows],
                    m,
                    device,
                    gather=forward,
                )
                for a, i, s in self.inputs
            ]
            for lo in range(0, m, tile):
                segment = slice(lo, lo + tile)
                dest = [u[:, segment] for u in local] if forward else None
                yield rows, mapping[:, segment], [x[:, segment] for x in source], dest

    def forward(self, adj, tile, batch):
        # A projected output never needs the full Jacobian in reverse. Use
        # just the input directions if fewer than the feature components.
        width = max(map(len, self.images), default=0)
        direct = self.project and 0 < 3 * width < self.x.size(1)
        if direct:
            tile = min(tile, max(1, batch // 3))
            push = _directions(self.y, self.x, adj)
        else:
            self.jac, curvature = _partials(self.y, self.x, adj, batch)
        out = self.output.buffer("delta")
        for rows, iy, ix, dest in self._tiles(self.images, True, tile, joint=direct):
            x = self._gather(ix)
            if direct:
                hv, update = push(x)
            else:
                hv = torch.bmm(x, curvature[rows].transpose(1, 2))
                update = torch.bmm(x, self.jac[rows])
            self._scatter(dest, hv)
            out.index_add_(0, iy.flatten(), update.reshape(-1, 3, out.size(2)))
        if self.project:
            self.jac = None

    def _gather(self, ix):
        inputs = [a.buffer("delta")[i] for (a, _, _), i in zip(self.inputs, ix, strict=True)]
        return torch.cat(inputs, dim=-1).flatten(1, 2)

    def _scatter(self, ix, variations):
        for (a, _, _), i, v in zip(self.inputs, ix, variations.split(self.widths, -1), strict=True):
            a.buffer("variation").index_add_(0, i.flatten(), v.reshape(-1, 3, v.size(-1)))

    def reverse(self, tile):
        # H(a) dx was accumulated during the forward sweep. Propagate
        # J^T da unless we contracted da directly with the output tangents.
        if not self.project and self.output.variation is not None:
            labels = [self.output.back[k] for k in self.dst]
            for rows, iy, ix, _ in self._tiles(labels, False, tile):
                da = self.output.variation[iy].flatten(1, 2)
                self._scatter(ix, torch.bmm(da, self.jac[rows].transpose(1, 2)))
        self.output.delta = self.output.variation = self.jac = None


class Fields:
    """Compose local feature maps with explicit integer gathers and reductions."""

    def __init__(self, support, device):
        self.support, self.device = support, device
        self.span = 2 * support.span
        dims = 2 * self.span + 1
        self.mult = np.array([dims[1] * dims[2], dims[2], 1])
        x = torch.zeros((support.n, 3), dtype=torch.float64, device=device, requires_grad=True)
        self.displacements = _Field(x, [np.array([i]) for i in range(support.n)])
        self.ops = []

    @classmethod
    def from_crystal(cls, crystal, support, numbers):
        """Build a primitive field of center-to-neighbor vectors for an energy model."""
        self = cls(support, numbers.device)
        self.numbers = numbers
        self.center, self.neighbor = support.dst, support.src
        self.offsets = self.shifts(-support.S)
        r = (
            crystal.positions[self.neighbor]
            - crystal.positions[self.center]
            - support.S @ crystal.cell
        )
        reference = torch.as_tensor(r, device=self.device)
        self.vectors = self.apply(
            lambda u, v: reference + (v - u),
            self.centers(self.displacements),
            self.neighbors(self.displacements),
        )
        return self

    def centers(self, field):
        return field.rows(self.center)

    def neighbors(self, field):
        return field.rows(self.neighbor, self.offsets)

    def aggregate(self, function, *inputs):
        """Apply one function per directed bond, then sum its messages at each center."""
        return self.apply(function, *inputs, reduce=(self.center, self.support.n))

    def shifts(self, vectors):
        return (vectors @ self.mult) * self.support.n

    def apply(self, function, *inputs, reduce=None):
        """Apply a local map to row arguments and optionally sum into owners."""
        if not inputs or any(len(i) != len(inputs[0][1]) or len(i) != len(s) for _, i, s in inputs):
            raise ValueError("each field argument must supply one row per message")
        parts = [a.value[torch.as_tensor(i, device=self.device)] for a, i, _ in inputs]
        x = torch.cat(parts, dim=1)
        y = function(*x.split([p.size(1) for p in parts], dim=1))
        if (
            not isinstance(y, torch.Tensor)
            or y.ndim != 2
            or len(y) != len(x)
            or not y.size(1)
            or y.dtype != x.dtype
            or not torch.isfinite(y).all()
        ):
            raise ValueError("expected one finite FP64 feature vector per message")
        if reduce is not None:
            dst, size = reduce
            value = y.new_zeros(size, y.size(1)).index_add(
                0, torch.as_tensor(dst, device=y.device), y
            )
        else:
            dst, value = np.arange(len(y)), y
        field = _Field(value, None)
        self.ops.append(_Operation(inputs, dst, field, x, y))
        return field

    def _coordinates(self, labels):
        r = labels // self.support.n
        t = (r[:, None] + self.span @ self.mult) // self.mult % (2 * self.span + 1) - self.span
        if not np.array_equal(t @ self.mult, r):
            raise RuntimeError("field image outside planned range")
        return t

    def _project(self, field, acc, tile):
        """Terminate a reverse path by multiplying by its forward tangents.

        Contributions from every consumer have already been accumulated
        in the same frame. Each pair goes to the difference of its labels.
        """
        if field.variation is None:
            return
        p = self.support
        start_a, start_b = _starts(field.images), _starts(field.back)
        for i, (a, b) in enumerate(zip(field.images, field.back, strict=True)):
            if not len(a) or not len(b):
                continue
            t, s = self._coordinates(a), self._coordinates(b)
            if np.any(s.max(0) - t.min(0) > p.ranges) or np.any(t.max(0) - s.min(0) > p.ranges):
                raise RuntimeError("field pair outside planned range")
            l = ((a % p.n) * p.size + p.size // 2 - t @ p.out_mult) * p.n
            r = (s @ p.out_mult) * p.n + b % p.n
            left = torch.as_tensor(l, device=self.device)
            right = torch.as_tensor(r, device=self.device)
            D = field.delta[start_a[i] : start_a[i] + len(a)].flatten(0, 1)
            V = field.variation[start_b[i] : start_b[i] + len(b)].flatten(0, 1)
            step = min(tile, max(1, 2**18 // len(b)))
            for lo in range(0, len(a), step):
                hi = lo + step
                acc.add(left[lo:hi], right, D[3 * lo : 3 * hi] @ V.T)

    def run(self, crystal, site_energy, metadata, *, tile, batch):
        x, p = self.displacements, self.support
        if not isinstance(site_energy, _Field) or site_energy.value.shape != (p.n, 1):
            raise ValueError("last field must give one energy per primitive site")
        for inputs, allowed in zip(site_energy.images, p.orders[-1], strict=True):
            atoms, shifts = p.decode(allowed)
            if not np.all(np.isin(inputs, atoms + self.shifts(shifts))):
                raise ValueError("site energy field exceeds the declared neighborhood")
        energy = site_energy.value.sum()
        gradient, *adjoints = torch.autograd.grad(
            energy, (x.value, *(op.y for op in self.ops)), retain_graph=True
        )
        for field in [x, *(op.output for op in self.ops)]:
            field.back = field.images.copy()
        for op in reversed(self.ops):
            op.reverse_images()
        x.buffer("delta")[1:] = torch.eye(3, dtype=torch.float64, device=self.device)
        for op, adj in zip(self.ops, adjoints, strict=True):
            op.forward(adj, tile, batch)
        acc = ImageAccumulator(p, self.device)
        for op in reversed(self.ops):
            if op.project:
                self._project(op.output, acc, tile)
            op.reverse(tile)
        for i, (labels, start) in enumerate(zip(x.back, _starts(x.back), strict=True)):
            t = self._coordinates(labels)
            if np.any(np.abs(t) > p.ranges):
                raise RuntimeError("field image outside planned range")
            left = torch.tensor([(i * p.size + p.size // 2) * p.n], device=self.device)
            right = torch.as_tensor((t @ p.out_mult) * p.n + labels % p.n, device=self.device)
            acc.add(
                left, right, x.buffer("variation")[start : start + len(labels)].permute(2, 0, 1)
            )
        R, blocks = acc.finish()
        info = dict(
            metadata,
            plan=p.cost(),
            dtype="float64",
            energy_eV=energy.item(),
            derivative="primitive local Jacobians and translated adjoint variations",
            projected_fields=sum(bool(op.project) for op in self.ops),
        )
        return IFCs(crystal, R, blocks, info, -gradient.cpu().numpy())
