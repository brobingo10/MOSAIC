"""One shared bond derivative and a streamed image lift for affine networks.

Workers 04 and 11 provide the independent sender/dual construction and
projection rules. The only architecture-specific functions below describe
the two endpoints and the fixed-geometry input. No model hooks or patching.
"""

from types import SimpleNamespace

import torch
from torch.autograd import grad

from mosaic._accelerate.joint import joint_geometry
from mosaic._linear import _unbiased
from mosaic._omat import ElementLinear

from ._angular import AngularPlan
from ._images import Grid, Images
from ._runtime import Unavailable


class FixedSkip:
    """Contract all fixed scalar node attributes once per site, including learned ones."""

    def __init__(self, sc, attrs):
        self.layers = ElementLinear(sc)
        if attrs.ndim != 2 or attrs.requires_grad or attrs.dtype != torch.float64:
            raise ValueError("fixed FP64 attributes required")
        self.params = []
        for sl, c, dest, w, scale in self.layers.paths:
            if attrs.size(1) != w.size(0):
                raise ValueError("wrong node attribute width")
            # w has dimensions (attribute, input channel, output channel).
            # Its transpose restores the checkpoint's contiguous weight layout.
            weights = torch.matmul(attrs, w.transpose(0, 1)).transpose(0, 1)
            self.params.append((sl, c, dest, weights * scale))

    def __call__(self, t):
        n, rows, _ = t.shape
        groups = [None] * len(self.layers.widths)
        for sl, c, dest, w in self.params:
            x = t[:, :, sl].reshape(n, rows, c, -1).transpose(-2, -1)
            y = torch.bmm(x.reshape(n, -1, c), w)
            y = y.view(n, rows, -1, w.size(-1)).transpose(-2, -1).reshape(n, rows, -1)
            groups[dest] = y if groups[dest] is None else groups[dest] + y
        return torch.cat(
            [
                x if x is not None else t.new_zeros(n, rows, m)
                for m, x in zip(self.layers.widths, groups, strict=True)
            ],
            -1,
        )


class Layer:
    """One approved native affine step. The receiver projection has no bias."""

    def __init__(self, step):
        self.step = step
        if hasattr(step, "conv"):
            c = step.conv
            self.norm = getattr(c, "avg_num_neighbors_norm", None)
            if not _unbiased(c.linear_1, c.linear_2) or (
                self.norm is None and not hasattr(c, "scatter_norm_factor")
            ):
                raise Unavailable("unsupported NequIP endpoint")
            scalar = getattr(c, "scatter_norm_factor", None)
            self.scale = 1.0 if scalar is None else float(scalar)
            self.up, self.down = c.linear_1, c.linear_2
            self.skip = c.sc
            if self.skip is not None:
                try:
                    ElementLinear(self.skip)
                except ValueError as exc:
                    raise Unavailable(str(exc)) from exc
            self.radial = c.edge_mlp
            self.pair = step.pair
            self.residual = step.resnet
            self.nequip = True
            self.angular = AngularPlan(c.tp_scatter.tp)
        else:
            _, intro, up, con, down, out = step.block
            if (
                step.modal >= 0
                or con.is_parallel
                or type(intro).__name__ != "SelfConnectionLinearIntro"
                or type(out).__name__ != "SelfConnectionOutro"
                or not _unbiased(up.linear, down.linear, intro.linear)
                or con.denominator.numel() != 1
            ):
                raise Unavailable("unsupported SevenNet endpoint")
            self.denominator = con.denominator.detach()
            self.up, self.post = up.linear, down.linear
            self.down = self._seven
            self.skip = intro.linear
            self.radial = con.weight_nn
            self.pair = None
            self.residual = False
            self.nequip = False
            self.angular = AngularPlan(con.convolution)

    def _seven(self, t):
        return self.post(t / self.denominator)

    def lift(self, x, src=None):
        out = self.up(x)
        if not self.nequip:
            return out
        if self.norm is None:
            return out * self.scale
        # NequIP normalizes the projected sender before the scatter.
        # Bond leaves use one row per source occurrence. Image tangents
        # have a separate direction axis behind each primitive site.
        return out * (self.scale[src] if src is not None else self.scale[:, None, :])

    def local(self, x, attrs):
        if self.skip is None:
            return None
        return self.skip(x, attrs) if self.nequip else self.skip(x)

    def features(self, types, link, r):
        if self.nequip:
            attrs = self.step.embed({"atom_types": types})["node_attrs"]
            data = {"atom_types": types, "edge_index": link, "edge_vectors": r, "node_attrs": attrs}
            for layer in self.step.basis:
                data = layer(data)
            return data, attrs, data["edge_attrs"], data["edge_embedding"]
        embed, _, _, con, _, _ = self.step.block
        data = embed({"edge_index": link, "edge_vec": r})
        return data, None, data[con.key_filter], data[con.key_weight_input]


def prepare(b):
    """Caller has already checked the operator layout, signature, species and graph."""
    steps = b._message_steps()
    first = steps[0]
    if b.name == "nequip":
        if any(tuple(v.basis) != tuple(first.basis) or v.embed is not first.embed for v in steps):
            raise Unavailable("edge basis is not shared")
    elif b.name == "sevennet":
        if any(v.block[0] is not first.block[0] for v in steps):
            raise Unavailable("edge basis is not shared")
    else:
        raise Unavailable("unqualified affine adapter")
    return [Layer(s) for s in steps]


@torch.enable_grad()
def tape(b, crystal, p, types, layers):
    """Detached stage boundaries, one shared geometry, separate adjoints.

    Each physical bond has its own sender leaf. Reverse only the numerical
    adjoints through the site recursion. No Cartesian tangent of an initial
    species embedding exists. The terminal pair is differentiated once.
    """
    n, dev = p.n, types.device
    src, dst = (torch.as_tensor(v, device=dev, dtype=torch.long) for v in (p.src, p.dst))
    shift = torch.as_tensor(p.S, dtype=torch.float64, device=dev)
    positions = torch.tensor(crystal.positions, device=dev)
    r = (
        positions[src] - positions[dst] - shift @ positions.new_tensor(crystal.cell)
    ).requires_grad_()
    link = torch.stack((dst, src))
    data, attrs, angular, radial = layers[0].features(types, link, r)
    old = b._inputs(types)[0].detach()
    constant = []
    state = []
    for i, op in enumerate(layers):
        old = old.detach().requires_grad_(i > 0)
        x = old[src].detach().requires_grad_(i > 0)
        w = op.radial(radial)
        if op.nequip and op.norm is not None:
            op.scale = op.norm({"atom_types": types, "node_features": r.new_ones(n, 1)})[
                "node_features"
            ]
        m = op.angular.tp(op.lift(x, src), angular, w)
        z = op.down(m.new_zeros((n, m.size(1))).index_add_(0, dst, m))
        skip = op.local(old, attrs)
        if skip is not None:
            z = z + skip
        # This fresh leaf separates the nonlinear site VJP from the bond VJP.
        u = z.detach().requires_grad_()
        y = op.step.finish(types, u, old)
        if op.pair is not None:
            if i + 1 != p.depth:
                raise ValueError("expected terminal additive pair potential")
            pair = op.pair(dict(data, atomic_energy=y.new_zeros(n, 1)))["atomic_energy"].reshape(
                n, 1
            )
            constant.append((pair, torch.ones_like(pair)))
            y = y + pair.detach()
        state.append(SimpleNamespace(op=op, old=old, x=x, m=m, z=z, u=u, y=y, w=w.detach()))
        old = y
    if y.shape != (n, 1) or y.dtype != torch.float64:
        raise ValueError("expected extensive FP64 site energies")
    adj = torch.ones_like(y)
    for i in reversed(range(len(state))):
        lr = state[i]
        eta = adj.detach().requires_grad_(i + 1 != p.depth)
        inputs = (lr.u, lr.old) if i and lr.op.residual else (lr.u,)
        first = grad(lr.y, inputs, eta, create_graph=True)
        lr.site = (first, inputs, eta)
        if i:
            a, bond, local = grad(
                lr.z, (lr.m, lr.x, lr.old), first[0].detach(), retain_graph=True, allow_unused=True
            )
            adj = bond.new_zeros(lr.old.shape).index_add_(0, src, bond)
            if local is not None:
                adj.add_(local)
            if len(first) > 1:
                adj.add_(first[1].detach())
        else:
            (a,) = grad(lr.z, lr.m, first[0].detach(), retain_graph=True)
        lr.a = a.detach().requires_grad_()
    parts = joint_geometry(
        r,
        [lr.m for lr in state],
        [lr.a for lr in state],
        [lr.x for lr in state[1:]],
        constant=constant,
    )
    for lr, j, c in zip(state, parts.jacobians, (None, *parts.mixed), strict=True):
        lr.J, lr.B = j, c
        del lr.x, lr.m, lr.z, lr.a, lr.y, lr.u, lr.old
    g = parts.gradient
    forces = torch.zeros_like(positions).index_add_(0, dst, g).index_add_(0, src, g, alpha=-1.0)
    return SimpleNamespace(
        energy=y.detach().sum().item(),
        forces=forces.cpu().numpy(),
        src=src,
        dst=dst,
        shift=shift,
        K=parts.curvature,
        device=dev,
        layers=state,
        angular=angular.detach(),
        attrs=attrs,
    )


def _push(lr, jet, images, prev, limit):
    """Down-project each tile immediately. The large raw TP output dies here."""
    n, s, op = images.n, images.width, lr.op
    w = op.angular.fout
    count = n * s
    # Direct values occupy only the first shell. Reuse a contiguous dense
    # tile for the wide angular transport, even for many thousands of images.
    if prev is None or count <= limit:
        dm = lr.J.new_zeros(count, 3, w)
        dm.index_add_(0, images.direct, lr.J)
        dm.index_add_(0, images.center, lr.J, alpha=-1)
        if prev is not None:
            x = op.lift(prev).view(-1, 3, op.angular.fin).contiguous()
            op.angular.bind(jet.angular, lr.w).add(x, images.links, dm)
        dz = op.down(dm.flatten(0, 1)).reshape(n, 3 * s, -1)
        del dm
    else:
        x = op.lift(prev).view(-1, 3, op.angular.fin).contiguous()
        bound = op.angular.bind(jet.angular, lr.w)
        # Down is linear and unbiased. Deposit J directly in the narrower
        # gate coordinates to avoid materializing an all-image message.
        J = op.down(lr.J.flatten(0, 1)).reshape(len(lr.J), 3, -1)
        dz = J.new_empty(count, 3, J.shape[-1])
        buf = J.new_empty(limit, 3, w)
        for lo in range(0, count, limit):
            dm = buf[: count - lo].zero_()
            bound.add(x, images.links, dm, first=lo)
            dz[lo : lo + len(dm)].copy_(op.down(dm.flatten(0, 1)).view(len(dm), 3, -1))
        dz.index_add_(0, images.direct, J)
        dz.index_add_(0, images.center, J, alpha=-1)
        dz = dz.view(n, 3 * s, -1)
        del dm, buf, J, bound
    del lr.J, lr.w
    if prev is not None:
        del x
        if op.skip is not None:
            skip = FixedSkip(op.skip, jet.attrs) if op.nequip else op.skip
            dz[:, : prev.size(1)].add_(skip(prev))
    return dz


def _site(lr, prev, dz, acc, images, tile):
    """Consume local HVPs immediately, writing only continuing tangents."""
    first, inputs, eta = lr.site
    n, s = images.n, images.width
    left, right = images.pairs.view(2, n, s)
    targets = inputs + ((eta,) if eta.requires_grad else ())
    nxt = dz.new_empty(n, 3 * s, eta.size(1)) if eta.requires_grad else None
    for lo in range(0, s, tile):
        hi = min(lo + tile, s)
        rows = slice(3 * lo, 3 * hi)
        seeds = (dz[:, rows].transpose(0, 1),)
        if len(inputs) > 1:
            x = prev[:, rows]
            if x.size(1) < 3 * (hi - lo):
                x = torch.nn.functional.pad(x, (0, 0, 0, 3 * (hi - lo) - x.size(1)))
            seeds += (x.transpose(0, 1),)
        result = grad(
            first, targets, seeds, is_grads_batched=True, allow_unused=True, retain_graph=hi < s
        )
        product = torch.bmm(result[0].transpose(0, 1), dz.transpose(1, 2))
        if len(inputs) > 1 and result[1] is not None:
            product[:, :, : prev.size(1)].baddbmm_(result[1].transpose(0, 1), prev.transpose(1, 2))
        if nxt is not None:
            nxt[:, rows].copy_(result[-1].transpose(0, 1))
        acc.add(left[:, lo:hi], right, product)
        del product, result
    del lr.site
    return nxt


@torch.no_grad()
def images(jet, p, tile, angular_rows, return_bytes, receiver=None):
    acc = Grid(p, jet.device, return_bytes=return_bytes)
    acc.edges(jet)
    maps = receiver(p, jet.device) if receiver is not None else None
    prev = None
    for k, lr in enumerate(jet.layers, 1):
        m = maps[k - 1] if maps is not None else Images(p, k, jet.device, padded=True)
        if k > 1:
            m.add_mixed(acc.grid, lr.B, prev.view(-1, 3, prev.size(2)))
            del lr.B
        dz = _push(lr, jet, m, prev, angular_rows)
        prev = _site(lr, prev, dz, acc, m, tile)
        # A padded lane starts at zero, receives no link, and stays zero
        # under the strictly linear push, skip and previous prefix copies.
        del m, dz
        jet.layers[k - 1] = None
    return acc.finish()
