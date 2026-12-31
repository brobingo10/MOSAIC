"""Interpret audited native steps at the boundary of the affine transports.

The adapter has already checked the exact operators, energy, locality and
trained state. These additional tests concern the action on tangents, which
can have fewer eligible endpoints than the native energy.
"""

from dataclasses import dataclass

from torch.nn.functional import one_hot

from mosaic._linear import _unbiased
from mosaic._portable import _NQConvolution, _SevenStep

from . import Unsupported
from .angular import fixed_tail


@dataclass(frozen=True)
class AngularEndpoint:
    """Lift a sender, contract per-edge weights, sum, project, add a local skip.

    Scaling a sender by its type and dividing an entire receiver by a scalar
    are distinct operations. A constant suffix has zero tangent, but need
    not have a zero primal. Only adapters can certify zero-input intercepts.
    """

    up: object
    down: object
    tp: object
    radial: object
    skip: object
    attribute_skip: bool
    basis: tuple
    angular_key: str
    radial_key: str
    embed: object = None
    species_width: int = 0
    norm: object = None
    scale: float = 1.0
    denominator: object = None
    up_tail: int = 0
    down_tail: int = 0
    pair: object = None
    residual: bool = False

    def features(self, types, link, r, cached=None):
        if self.embed is not None:
            attrs = self.embed({"atom_types": types})["node_attrs"]
            data = cached
            if data is None:
                data = {
                    "atom_types": types,
                    "edge_index": link,
                    "edge_vectors": r,
                    "node_attrs": attrs,
                }
                for layer in self.basis:
                    data = layer(data)
        else:
            attrs = one_hot(types, self.species_width).double() if self.attribute_skip else None
            data = (
                cached if cached is not None else self.basis[0]({"edge_index": link, "edge_vec": r})
            )
        return data, attrs

    def normalize(self, types, r):
        if self.norm is None:
            return self.scale
        return self.norm({"atom_types": types, "node_features": r.new_ones(len(types), 1)})[
            "node_features"
        ]

    def project(self, values):
        if self.denominator is not None:
            values = values / self.denominator
        return self.down(values)

    def local(self, x, attrs):
        if self.skip is None:
            return None
        return self.skip(x, attrs) if self.attribute_skip else self.skip(x)


def angular(step):
    """Decode only the native step types supplied by the qualified adapters."""
    if type(step) is _NQConvolution:
        c = step.conv
        norm = getattr(c, "avg_num_neighbors_norm", None)
        if not _unbiased(c.linear_1, c.linear_2) or (
            norm is None and not hasattr(c, "scatter_norm_factor")
        ):
            raise Unsupported("unknown angular endpoint")
        scale = getattr(c, "scatter_norm_factor", None)
        return AngularEndpoint(
            up=c.linear_1,
            down=c.linear_2,
            tp=c.tp_scatter.tp,
            radial=c.edge_mlp,
            skip=c.sc,
            attribute_skip=c.sc is not None,
            basis=tuple(step.basis),
            angular_key="edge_attrs",
            radial_key="edge_embedding",
            embed=step.embed,
            norm=norm,
            scale=1.0 if scale is None else float(scale),
            pair=step.pair,
            residual=step.resnet,
        )
    if type(step) is _SevenStep:
        embed, intro, up, c, down, out = step.block
        if (
            c.is_parallel
            or type(out).__name__ != "SelfConnectionOutro"
            or not _unbiased(up.linear, down.linear, getattr(intro, "linear", None))
            or getattr(intro, "key_operand", "node_attr") != "node_attr"
            or c.denominator.numel() != 1
        ):
            raise Unsupported("biased or unqualified endpoint")
        attr = hasattr(intro, "fc_tensor_product")
        return AngularEndpoint(
            up=up.linear,
            down=down.linear,
            tp=c.convolution,
            radial=c.weight_nn,
            skip=intro.fc_tensor_product if attr else intro.linear,
            attribute_skip=attr,
            basis=(embed,),
            angular_key=c.key_filter,
            radial_key=c.key_weight_input,
            species_width=step.width,
            denominator=c.denominator.detach(),
            up_tail=fixed_tail(up, step.modal, step.nmodal),
            down_tail=fixed_tail(down, step.modal, step.nmodal),
        )
    raise Unsupported("unknown angular step")


def shared_basis(operations):
    """One physical edge basis, with the same embedding and fields at every depth."""
    first = operations[0]
    if any(
        op.embed is not first.embed
        or op.basis != first.basis
        or op.angular_key != first.angular_key
        or op.radial_key != first.radial_key
        for op in operations[1:]
    ):
        raise Unsupported("edge basis is not shared")
