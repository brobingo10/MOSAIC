"""Scalar local fields on a crystal quotient, with independent image variations.

The nonlinear program sees one invocation per row orbit. Weighted sums recover
the periodic reference. Forward derivatives then carry unrestricted labelled
coordinates, with a separate tangent and curvature for every input argument.
"""

from dataclasses import dataclass

import numpy as np
import torch

from mosaic._bonds import _angles
from mosaic._derivatives import directions, partials
from mosaic._images import ImageAccumulator

from . import Unsupported
from .images import InvariantRows, encoded, join, product
from .symmetry import representatives


class Rows:
    def __init__(self, g, perm, root, device=None):
        self.perm, self.root = perm, root
        self.rep, self.owner, self.op = representatives(perm, g.unit)
        self.weight = np.bincount(self.owner)
        self.mult = torch.tensor(self.weight, dtype=torch.float64, device=device)[:, None]
        self.stab = [np.flatnonzero(perm[:, i] == i) for i in self.rep]
        if not np.array_equal(root[perm], g.pi[:, root]):
            raise ArithmeticError("noncovariant field origin")
        if any(len(h) * m != g.order for h, m in zip(self.stab, self.weight, strict=True)):
            raise ArithmeticError("wrong row multiplicity")

    def __len__(self):
        return len(self.root)


@dataclass
class Field:
    rows: Rows
    value: torch.Tensor
    tangent: list | None = None
    uses: int = 0
    polar: bool = False
    adjoint: torch.Tensor | None = None

    def take(self, index=None, shift=None):
        if index is None:
            index = np.arange(len(self.rows))
        if shift is None:
            shift = np.zeros((len(index), 3), dtype=np.int64)
        return self, index, shift


@dataclass
class Operation:
    rows: Rows
    x: torch.Tensor
    y: torch.Tensor
    inputs: tuple
    output: Field
    dst: np.ndarray | None
    raw: tuple | None = None
    local: tuple | None = None
    site: tuple | None = None
    serial: bool = False


class ScalarTape:
    """Root kinds are atoms, directed bonds and ordered pairs of incident bonds."""

    def __init__(
        self,
        c,
        p,
        types,
        group,
        edge_perm,
        angle_cut,
        *,
        compress=True,
        audit=False,
        reuse=False,
        product_budget=0,
    ):
        self.product_budget = product_budget
        self.c, self.reuse = c, reuse
        self.p, self.g, self.types = p, group, types
        self.i, self.j, self.t = p.dst, p.src, -p.S
        self.vectors = c.positions[self.j] - c.positions[self.i] + self.t @ c.cell
        self.ops = []
        self.atom = Rows(group, group.pi, np.arange(p.n), types.device)
        self.edge = Rows(group, edge_perm, p.dst, types.device)
        self.angle = None
        if angle_cut is not None:
            a, b = _angles(
                np.stack((self.i, self.j)), np.linalg.norm(self.vectors, axis=1) < angle_cut
            )
            if len(a):
                self.a, self.b = a, b
                count = len(p.src)
                key = a * count + b
                order = np.argsort(key)
                pair = edge_perm[:, a] * count + edge_perm[:, b]
                if not np.all(np.sort(pair, axis=1) == key[order]):
                    raise Unsupported("angle graph not preserved")
                perm = order[np.searchsorted(key[order], pair)]
                self.angle = Rows(group, perm, p.dst[a], types.device)
        self.compress, self.audit = compress, audit
        self.slots, self.axes = {}, {}
        self.stats = {
            "primitive_rows": 0,
            "representative_rows": 0,
            "cartesian_rows": 0,
            "sampled_rows": 0,
            "padded_rows": 0,
            "dual_reuse": self.reuse,
            "scalar_products": 0,
            "max_product_error": 0.0,
            "right_input_words_avoided": 0,
            "local_widths": [],
            "max_tangent_error": 0.0,
        }

    def check_clamp(self):
        """Do not transport across a nondifferentiable angular boundary."""
        if self.angle is None:
            return
        a, b = (torch.as_tensor(self.vectors[leg]) for leg in (self.a, self.b))
        cosine = ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))).abs()
        limit = 1.0 - 1.0e-7
        active = (cosine < limit).numpy()
        if torch.any((cosine - limit).abs() <= 64 * torch.finfo(cosine.dtype).eps) or np.any(
            active[self.angle.perm] != active
        ):
            raise Unsupported("unstable angular clamp branch")

    def radial(self):
        return self.geometry(
            self.edge, lambda r: r.norm(dim=1, keepdim=True), np.arange(len(self.i))
        )

    def geometry(self, rows, fn, *legs):
        """Independent private vectors per invocation. Restore endpoint signs later."""
        x = torch.tensor(
            np.concatenate([self.vectors[leg[rows.rep]] for leg in legs], 1),
            dtype=torch.float64,
            device=self.types.device,
            requires_grad=True,
        )
        y = fn(*x.split(3, dim=1))
        return self._record(rows, x, y, (), None, legs)

    def apply(self, rows, fn, *inputs, reduce=None, serial=False):
        parts = []
        for src, idx, shift in inputs:
            if len(idx) != len(rows) or shift.shape != (len(rows), 3):
                raise ValueError("incomplete row input")
            if not np.array_equal(idx[rows.perm], src.rows.perm[:, idx]):
                raise ArithmeticError("non-equivariant field gather")
            lifts = self.g.b[:, src.rows.root[idx]] - self.g.b[:, rows.root]
            if not np.array_equal(shift[rows.perm], shift @ self.g.W + lifts):
                raise ArithmeticError("bad field frame shift")
            parts.append(src.value[src.rows.owner[idx[rows.rep]]])
            src.uses += 1
        x = torch.cat(parts, dim=1)
        if self.reuse:
            x = x.detach().requires_grad_()
        y = fn(*x.split([a.size(1) for a in parts], dim=1))
        return self._record(rows, x, y, inputs, reduce, None, serial=serial)

    def _record(self, rows, x, y, inputs, reduce, raw, *, serial=False):
        if (
            y.ndim != 2
            or len(y) != len(rows.rep)
            or not y.size(1)
            or y.dtype != torch.float64
            or not torch.isfinite(y).all()
        ):
            raise ValueError("invalid invariant row")
        if reduce is None:
            out = Field(rows, y)
            dst = None
        else:
            target, dst = reduce
            if not np.array_equal(dst[rows.perm], target.perm[:, dst]) or not np.array_equal(
                rows.root, target.root[dst]
            ):
                raise ArithmeticError("invalid reduction or translated origin")
            selected = target.owner[dst[rows.rep]]
            weight, rem = np.divmod(rows.weight, target.weight[selected])
            if np.any(rem):
                raise ArithmeticError("nonintegral quotient multiplicity")
            z = y.new_zeros(len(target.rep), y.size(1))
            values = z.index_add(
                0,
                torch.as_tensor(selected, device=y.device),
                y * torch.tensor(weight, device=y.device)[:, None],
            )
            out = Field(target, values)
        self.ops.append(Operation(rows, x, y, inputs, out, dst, raw, serial=serial))
        return out

    def _take(self, rows, data, i, shift, polar=False):
        pos = rows.owner[i]
        keys, values = data[pos]
        op = rows.op[i]
        if op == self.g.unit and not np.any(shift):
            return keys, values
        sites, t = self.p.decode(keys)
        site, t = self.g.apply(op, rows.root[rows.rep[pos]], sites, t)
        Q = torch.as_tensor(self.g.Q[op], device=values.device)
        val = Q @ values
        return encoded(self.p, site, t + shift), val @ Q.T if polar else val

    def _geometry_input(self, op, row):
        legs = np.array([leg[row] for leg in op.raw])
        labels = np.r_[self.i[legs[0]], self.j[legs] + self.t[legs] @ self.p.mult * self.p.n]
        u = op.x.new_zeros((1 + len(legs), 3, 3 * len(legs)))
        u[1:] = torch.eye(3 * len(legs), dtype=u.dtype, device=u.device).reshape(len(legs), 3, -1)
        u[0] = -u[1:].sum(0)
        if len(np.unique(labels)) != len(labels):
            raise ArithmeticError("duplicated input on local geometry")
        return labels, u

    def _gather(self, op, row):
        if op.raw is not None:
            return self._geometry_input(op, row)
        return join(
            [
                self._take(a.rows, a.tangent, index[row], shift[row], a.polar)
                for a, index, shift in op.inputs
            ],
            add=False,
        )

    def _scatter(self, op, values):
        rows = op.output.rows
        if op.dst is None:
            return values
        sums = []
        for y in rows.rep:
            messages = np.flatnonzero(op.dst == y)
            data = [self._take(op.rows, values, m, 0) for m in messages]
            sums.append(join(data, add=True, width=op.y.size(1), device=op.y.device))
        return sums

    def _local(self, op, adj, inputs):
        """Differentiate independent output rows in the cheaper of two bases."""
        v = max(map(len, inputs))
        self.stats["padded_rows"] += v * len(inputs)
        self.stats["local_widths"].append([len(inputs), v, op.x.size(1), op.y.size(1)])
        if v == 0:
            return [
                (op.x.new_empty(0, op.x.size(1)), op.y.new_empty(0, op.y.size(1))) for x in inputs
            ]
        block = op.x.new_zeros(len(inputs), v, op.x.size(1))
        for i, x in enumerate(inputs):
            block[i, : len(x)] = x
        full = (
            op.x.size(1) <= v
            and len(inputs) * op.x.size(1) * (op.x.size(1) + op.y.size(1)) <= 2**22
        )
        if op.site is not None:
            from .reuse import site_rows

            step = (
                64
                if full
                else min(128, max(1, 2**19 // (len(inputs) * (op.x.size(1) + op.y.size(1)))))
            )
            if op.serial:
                self.stats.setdefault("ordinary_seed_counts", []).append(
                    op.x.size(1) if full else v
                )
            h, j = site_rows(op, block, step, full, serial=op.serial)
        elif op.local is not None:
            jac, K = op.local
            h, j = torch.bmm(block, K), torch.bmm(block, jac)
        elif full:
            jac, K = partials(op.y, op.x, adj, 64)
            h, j = torch.bmm(block, K), torch.bmm(block, jac)
        else:
            pull = directions(op.y, op.x, adj)
            step = min(128, max(1, 2**19 // (len(inputs) * (op.x.size(1) + op.y.size(1)))))
            h, j = zip(*(pull(chunk) for chunk in block.split(step, 1)), strict=True)
            h, j = torch.cat(h, dim=1), torch.cat(j, dim=1)
        return [(h[i, : len(x)], j[i, : len(x)]) for i, x in enumerate(inputs)]

    def _orbit(self, rows, loc, m, labels):
        key = (id(rows), loc, labels.tobytes())
        if key not in self.slots:
            self.slots[key] = InvariantRows(
                self.p,
                self.g,
                rows.root[m],
                labels,
                rows.stab[loc],
                self.axes,
                device=self.types.device,
            )
        return self.slots[key]

    def _variation(self, op, adj, acc):
        rows = op.rows
        self.stats["primitive_rows"] += len(rows)
        self.stats["representative_rows"] += len(rows.rep)
        packets = []
        for loc, m in enumerate(rows.rep):
            admissible = (
                self.compress
                and op.raw is None
                and not any(a.polar for a, _, _ in op.inputs)
                and len(rows.stab[loc]) > 1
            )
            choice = None
            if self.product_budget and admissible:
                from .invariant_product import sampled_input

                choice = sampled_input(self, op, loc, m)
            if choice is not None:
                labels, U, V, orbit, tile = choice
                self.stats["scalar_products"] += 1
                self.stats["right_input_words_avoided"] += (
                    3 * (len(labels) - len(orbit.rep)) * op.x.size(1)
                )
            else:
                labels, U = self._gather(op, m)
                orbit = self._orbit(rows, loc, m, labels) if admissible and len(labels) else None
                V = U.flatten(0, 1) if orbit is None else orbit.sample(U)
                tile = 0
            self.stats["cartesian_rows"] += 3 * len(labels)
            self.stats["sampled_rows"] += len(V)
            if self.audit and orbit is not None:
                diff = float((orbit.expand(V) - U).abs().max())
                if not diff < 1e-9:
                    raise ValueError(f"incorrect invariant tangent {diff}")
                self.stats["max_tangent_error"] = max(diff, self.stats["max_tangent_error"])
            packets.append((labels, U, V, orbit, tile))
        partial = self._local(op, adj, [q[2] for q in packets])
        values = []
        op.site = None
        for (labels, U, V, orbit, tile), (H, J), mult in zip(
            packets, partial, rows.weight, strict=True
        ):
            if orbit is None:
                product(
                    acc, labels, H.view(len(labels), 3, -1) if len(labels) else U, U, scale=mult
                )
                new = J.reshape(len(labels), 3, op.y.size(1))
            else:
                if tile:
                    from .invariant_product import contract

                    error = contract(acc, labels, orbit, H, V, mult, tile, original=U)
                    self.stats["max_product_error"] = max(self.stats["max_product_error"], error)
                else:
                    orbit.contract(acc, labels, H, U, mult)
                new = orbit.expand(J)
            values.append((labels, new))
        op.output.tangent = self._scatter(op, values)
        for a, _, _ in op.inputs:
            a.uses -= 1
            if a.uses == 0:
                a.tangent = None

    def _reverse(self, energy):
        """Unweighted per-physical-row duals via the quotient gather adjoint."""
        energy.adjoint = torch.ones_like(energy.value)
        for op in reversed(self.ops):
            dst = op.output
            adj = dst.adjoint
            if adj is None:
                raise ValueError("unreachable row in reverse program")
            if op.dst is not None:
                adj = adj[dst.rows.owner[op.dst[op.rows.rep]]]
            eta = adj.detach().requires_grad_()
            dx = torch.autograd.grad(op.y, op.x, eta, create_graph=True)[0]
            if not torch.isfinite(dx).all():
                raise ArithmeticError("nonfinite row covector")
            op.site = (dx, eta)
            dst.adjoint = None
            col = 0
            for src, index, _ in op.inputs:
                ids = src.rows.owner[index[op.rows.rep]]
                copies, rem = np.divmod(op.rows.weight, src.rows.weight[ids])
                if np.any(rem):
                    raise ArithmeticError("nonintegral quotient pullback")
                if src.adjoint is None:
                    src.adjoint = torch.zeros_like(src.value)
                end = col + src.value.size(1)
                src.adjoint.index_add_(
                    0,
                    torch.as_tensor(ids, device=dx.device),
                    dx.detach()[:, col:end] * torch.as_tensor(copies, device=dx.device)[:, None],
                )
                col = end

    def run(self, c, energy, meta):
        if energy.rows is not self.atom or energy.value.shape != (len(self.atom.rep), 1):
            raise ValueError("expected site energies")
        E = (energy.value * self.atom.mult).sum()
        geo = [op for op in self.ops if op.raw is not None]
        if self.reuse:
            self._reverse(energy)
            adjoints = [None] * len(self.ops)
            forces = [op.site[0].detach() for op in geo]
        else:
            grad = torch.autograd.grad(
                E, [op.y for op in self.ops] + [op.x for op in geo], retain_graph=True
            )
            adjoints = [
                h / op.rows.mult for op, h in zip(self.ops, grad[: len(self.ops)], strict=True)
            ]
            forces = [h / op.rows.mult for op, h in zip(geo, grad[len(self.ops) :], strict=True)]
        F = np.zeros((self.p.n, 3))
        for op, h in zip(geo, forces, strict=True):
            # Lift each physical bond or angle exactly once.
            h = h.cpu().numpy()[op.rows.owner]
            Q = self.g.Q[op.rows.op]
            for k, leg in enumerate(op.raw):
                v = (Q @ h[:, 3 * k : 3 * k + 3, None]).squeeze(-1)
                np.add.at(F, self.i[leg], v)
                np.add.at(F, self.j[leg], -v)
        acc = ImageAccumulator(self.p, self.types.device)
        for pos, (op, adj) in enumerate(zip(self.ops, adjoints, strict=True)):
            try:
                self._variation(op, adj, acc)
            except RuntimeError as exc:
                exc.add_note(f"row {pos}, {op.x.shape} -> {op.y.shape}, serial={op.serial}")
                raise
        for m, (labels, _) in zip(self.atom.rep, energy.tangent, strict=True):
            if not np.all(np.isin(labels, self.p.orders[-1][m])):
                raise ArithmeticError("energy field exceeded declared support")
        self.g.average(self.p, acc.grid)
        return acc.result(
            c,
            meta,
            E.item(),
            F,
            derivative="invariant row orbits",
            edge_reps=len(self.edge.rep),
            angle_reps=0 if self.angle is None else len(self.angle.rep),
            angle_rows=0 if self.angle is None else len(self.angle),
            **self.stats,
        )
