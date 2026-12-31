"""One isolated affine pass with explicit reverse gathers and reusable site VJPs.

Fixed geometry features can be shared if all layers use the same modules
on the same ordered edges. State and output-dual leaves remain private.
"""

from types import SimpleNamespace

import torch
from torch.autograd import grad

from mosaic._derivatives import batched_rows, check_features

from .joint import component_rows, joint_geometry


def common_pre(steps, types, edge, r):
    """Return isolated preactivation and optional detached angular basis.

    Adapter-specific code ends at the same pre/finish boundary as v0.6.1.
    No value is cached across structures.
    """
    first = steps[0]
    if hasattr(first, "conv") and all(
        tuple(step.basis) == tuple(first.basis) and first.embed is step.embed for step in steps
    ):
        data = {
            "atom_types": types,
            "edge_index": edge,
            "edge_vectors": r,
            "node_attrs": first.embed({"atom_types": types})["node_attrs"],
        }
        for module in first.basis:
            data = module(data)
        cached = {k: data[k].detach() for k in ("edge_attrs", "edge_embedding")}

        def pre(step, h):
            d = step.conv(dict(data, node_features=h))
            z = d["node_features"]
            pair = None
            if step.pair is not None:
                d["atomic_energy"] = h.new_zeros(len(h), 1)
                pair = step.pair(d)["atomic_energy"].reshape(len(h), 1)
            return z, pair, cached

        return pre
    if hasattr(first, "block") and all(step.block[0] is first.block[0] for step in steps):
        data = first.block[0]({"edge_index": edge, "edge_vec": r})
        cached = {k: v.detach() for k, v in data.items() if isinstance(v, torch.Tensor)}

        def pre(step, h):
            d = dict(data, **step._data(types, h))
            for module in list(step.block)[1:]:
                d = module(d)
            return d["x"], None, cached

        return pre
    if hasattr(first, "sender") and all(
        first.expansion is step.expansion and first.cutoff == step.cutoff for step in steps
    ):
        dist = r.norm(dim=1)
        radial = first.expansion(dist)
        cutoff = (0.5 * (torch.cos(dist * torch.pi / first.cutoff) + 1.0))[:, None]

        def pre(step, h):
            w = step.filters(radial) * cutoff
            values = step.sender(h)[edge[1]] * w
            z = h.new_zeros(len(h), w.size(1)).index_add(0, edge[0], values)
            return step.receiver(z), None, {"filter": w.detach()}

        return pre

    def pre(step, h):
        return (*step.pre(types, h, edge, r), None)

    return pre


def _full_pre(steps, types, src, dst, r):
    """Retain the general private center construction, including its intercept."""
    n = len(types)
    m = len(src)
    basis = torch.arange(n, device=types.device)
    extended = types[torch.cat((basis, basis, dst, src))]
    center = torch.arange(2 * n, 2 * n + m, device=types.device)
    link = torch.stack((center, center + m))
    pre = common_pre(steps, extended, link, r)

    def evaluate(step, h):
        h0 = torch.cat((h[:n], h.new_zeros(n + m, h.size(1)), h[n:]))
        raw, pair, cached = pre(step, h0)
        # Subtract the zero-input intercept once per incident edge.
        messages = raw[center] - raw[n : 2 * n][dst]
        return torch.cat((raw[:n], messages)), None if pair is None else pair[center], cached

    return evaluate


def isolate(steps, types, initial, r, src, dst, n, owner, sender, *, endpoints=_full_pre):
    pre = endpoints(steps, types, src, dst, r)
    layers = []
    old = check_features(initial.detach(), n)
    for k, step in enumerate(steps):
        h = old[sender].requires_grad_(k > 0)
        values, pair, cached = pre(step, h)
        z = values[:n].detach().index_add(0, dst, values[n:].detach())
        residual = k > 0 and (hasattr(step, "sender") or getattr(step, "resnet", False))
        x = (torch.cat((z, old), 1) if residual else z).requires_grad_()
        y = check_features(
            step.finish(types, x[:, : z.size(1)], x[:, z.size(1) :] if residual else old), n
        )
        if pair is not None:
            if k != len(steps) - 1:
                raise ValueError("pair term must be terminal")
            y = y.index_add(0, dst, pair.detach())
        layers.append(
            SimpleNamespace(
                h=h,
                values=values,
                z=z.detach(),
                old=old,
                step=step,
                x=x,
                y=y,
                pair=pair,
                residual=residual,
                basis=cached,
                partial=None,
            )
        )
        old = y.detach()
    if old.shape != (n, 1):
        raise ValueError("one extensive energy per site required")
    adj = torch.ones_like(old)
    constants = []
    for k in reversed(range(len(layers))):
        lr = layers[k]
        lr.adj = adj
        if lr.pair is not None:
            constants.append((lr.pair, adj[dst]))
        eta = adj.detach().requires_grad_()
        dx = grad(lr.y, lr.x, eta, create_graph=True)[0]
        if not torch.isfinite(dx).all():
            raise ArithmeticError("nonfinite adjoint")
        lr.site = (dx, eta)
        width = lr.z.size(1)
        lr.a = dx[:, :width].detach()[owner].requires_grad_()
        if k:
            lr.partial = grad(lr.values, lr.h, lr.a, create_graph=True)[0]
            prev = dx[:, width:].detach() if lr.residual else torch.zeros_like(lr.old)
            adj = prev.index_add(0, sender, lr.partial.detach())
    jet = joint_geometry(
        r,
        [lr.values for lr in layers],
        [lr.a for lr in layers],
        [lr.h for lr in layers[1:]],
        constant=constants,
        retain=True,
        batched=not r.is_cuda,
    )
    return jet, layers, old.sum().item()


def site_matrices(lr, step):
    """Explicit weighted Hessian and continuing Jacobian from the reusable tape."""
    dx, eta = lr.site
    parts = []
    total = dx.sum(0)
    for low in range(0, len(total), step):
        h, j = batched_rows(total, (lr.x, eta), low, min(low + step, len(total)), allow_unused=True)
        parts.append((h.transpose(0, 1), j.transpose(0, 1)))
    A, B = zip(*parts, strict=True)
    return torch.cat(A, 1), torch.cat(B, 1)


def site_rows(lr, packed, step, full, *, serial=False):
    """Both local variations from the stored derivative of a site dual."""
    dx, eta = lr.site
    if full:
        if serial:
            # Certain scripted operators cannot consume a vmap BatchedTensor
            # after executor specialization. Select ordinary seeds in advance.
            A, B = component_rows(dx, (lr.x, eta), batched=False)
        else:
            A, B = site_matrices(lr, step)
        return torch.bmm(packed, A), torch.bmm(packed, B)

    def one(v):
        h, j = grad(dx, (lr.x, eta), v, allow_unused=True, retain_graph=True)
        return (
            # Preserve the vmap axis also on purely affine rows.
            torch.zeros_like(v) if h is None else h,
            torch.zeros_like(v[:, :1].expand_as(eta)) if j is None else j,
        )

    if serial:
        a, b = zip(*(one(v) for v in packed.unbind(1)), strict=True)
        return torch.stack(a, 1), torch.stack(b, 1)
    pull = torch.vmap(one, in_dims=1, out_dims=(1, 1))
    a, b = zip(*(pull(piece) for piece in packed.split(step, dim=1)), strict=True)
    return torch.cat(a, 1), torch.cat(b, 1)
