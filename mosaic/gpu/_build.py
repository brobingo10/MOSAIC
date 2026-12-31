"""Preflight and execution of full-list CUDA response kernels."""

from dataclasses import dataclass
from importlib.metadata import version

import torch

from mosaic import IFCs
from mosaic import _omat as omat
from mosaic._strategy import select
from mosaic._support import Support
from mosaic._trained import default_dtype

from . import _plan
from ._angular import AngularPlan
from ._runtime import Unavailable, current, module


@dataclass
class _Prepared:
    support: Support
    gap: float
    operations: object
    schedule: _plan.Schedule
    details: dict
    density: object = None
    receiver: object = None


def _identity(b):
    """Called after checking the restoration token and native versions."""
    dev = current(b.device)
    if torch.are_deterministic_algorithms_enabled():
        raise Unavailable("atomic FP64 accumulation has order-dependent rounding")
    if torch.cuda.get_device_capability(dev) != (12, 0) or torch.version.cuda != "12.8":
        raise Unavailable("unqualified GPU architecture or CUDA runtime")
    if any(t.device != dev for t in (*b.model.parameters(), *b.model.buffers())):
        raise Unavailable("select the restored model device")
    family = b.name
    if family not in ("nequip", "sevennet", "mace", "tace"):
        raise Unavailable("unqualified CUDA adapter")
    if family == "tace":
        if (
            b.convention != "native"
            or b.depth != 5
            or b.model.get_cutoff() != b.cutoff
            or b.model.get_max_neighbors() is not None
        ):
            raise Unavailable("requires native uncapped five-layer TACE")
    elif not b._intact():
        raise Unavailable("model changed since restoration")
    if family in ("nequip", "sevennet") and (not b.affine or not b.center_first):
        raise Unavailable("requires affine center-first receiver steps")
    return dev


@dataclass
class Planner:
    """A fresh CUDA plan for the actual graph and current free memory."""

    backend: object
    mode: str
    workspace_bytes: int | None
    host_table_limit: int | None

    def _layout(self, support):
        b = self.backend
        dev = _identity(b)
        p, gap = support
        if not p.degree or not all(map(len, p.edges)):
            raise Unavailable("isolated site")
        if b.name == "tace":
            rep = b.model.readout_fn.representation
            if any(
                layer.rejector.tp.irreps_out.dim > 16768
                or layer.rejector.tp.weight_numel > 2688
                or product.aces[0].irreps_out.dim > 16768
                for layer, product in zip(rep.interactions, rep.products, strict=True)
            ):
                raise Unavailable("TACE paths exceed CUDA workspace model")
            ops = [None] + [AngularPlan(layer.rejector.tp) for layer in list(rep.interactions)[1:]]
            original = "tace"
        else:
            original = select(b, p).engine
            if b.name == "mace":
                reason = omat.ineligible(b, p)
                if reason is not None or original != "omat":
                    raise Unavailable(reason or "unqualified MACE path")
                # _plan._omat prices these maxima. The CPU polynomial has
                # no corresponding width restriction.
                first, last = b.model.interactions
                if (
                    first.conv_tp.irreps_out.dim > 2048
                    or last.conv_tp.irreps_out.dim > 5120
                    or last.linear_up.irreps_in.dim > 512
                    or last.linear_up.irreps_out.dim > 512
                    or any(
                        layer.linear.irreps_out.dim > 2048
                        or sum(ir.dim for _, ir in layer.linear.irreps_out) > 16
                        or any(c > 128 for c, _ in layer.linear.irreps_out)
                        for layer in (first, last)
                    )
                    or any(product.linear.irreps_out.dim > 512 for product in b.model.products)
                ):
                    raise Unavailable("density MACE dimensions exceed CUDA workspace model")
                ops = AngularPlan(last.conv_tp)
            else:
                from ._affine import prepare

                if (
                    self.mode == "auto"
                    and self.workspace_bytes is None
                    and self.host_table_limit is None
                    and original == "graph"
                    and b.name == "nequip"
                    and b.depth == 2
                ):
                    raise Unavailable("retain the small translated graph")
                ops = prepare(b)
        return dev, p, gap, ops, original

    def forecast(self, crystal):
        """Inspect preferred and minimum demands without allocating a CUDA grid.

        Strict accelerated-layout inquiry, even if the current budget would
        prevent the build. CPU Support and the loaded model must still fit.
        """
        dev, p, gap, ops, original = self._layout(self.backend._support(crystal))
        options = list(_plan.options(p, self.backend, ops))
        return dict(
            p.cost(),
            cutoff_gap_A_capped=gap,
            release_engine=original,
            model_live_bytes=torch.cuda.memory_allocated(dev),
            available_bytes=_plan.available(dev),
            preferred=options[0][1],
            minimum=options[-1][1],
        )

    def prepare(self, c, *, crystal=None):
        b = self.backend
        dev, p, gap, ops, original = self._layout(c)
        host = _plan.host_table_bytes(p)
        if self.host_table_limit is not None and host > self.host_table_limit:
            raise MemoryError(
                f"dense host IFC arrays may need {host} bytes, limit {self.host_table_limit} bytes"
            )
        budget = _plan.available(dev)
        if self.workspace_bytes is not None:
            budget = min(self.workspace_bytes, budget)
        schedule, info = _plan.select(p, b, ops, budget)
        module("images.cu")
        if b.name == "tace":
            module("gate.cu")
        density = receiver = None
        if self.mode == "auto" and self.workspace_bytes is None and self.host_table_limit is None:
            if b.name == "mace" and crystal is not None:
                from . import _signed, _split

                density = _signed.choose(b, crystal, p, budget, info)
                if density is None:
                    density = _split.choose(b, p, budget, info)
            elif b.name == "nequip":
                from . import _scatter

                receiver = _scatter.choose(b, p, ops, schedule, budget, info)
        return _Prepared(
            p,
            gap,
            ops,
            schedule,
            dict(engine="gpu-" + b.name, release_engine=original, cutoff_gap_A_capped=gap, **info),
            density,
            receiver,
        )

    def execute(self, crystal, q):
        b = self.backend
        # The only fallback boundary is above. Never retry a CUDA error, OOM,
        # coefficient mismatch, nonfinite value, or failed differentiation.
        p, s = q.support, q.schedule
        info = dict(
            b.describe(),
            tile=b.tile,
            device=str(b.device),
            dtype="float64",
            cutoff_gap_A_capped=q.gap,
            engine=q.details["engine"],
            gpu=q.details,
            derivative="joint bond derivatives and fused signed image transport",
        )
        if b.name == "tace":
            from tace.utils.utils import torch_default_dtype

            from mosaic._accelerate import tace_jet as _tace_jet
            from mosaic._accelerate.eligibility import preserve_tace_graph

            from . import _tace

            atoms = crystal.to_ase()
            batch = preserve_tace_graph(b, crystal, p)
            src, dst = batch.edge_index.cpu().numpy()
            p = Support(len(crystal), src, dst, batch.edge_shifts.cpu().numpy(), b.depth)
            with torch_default_dtype(torch.float64), torch.enable_grad():
                jet = _tace_jet.build(b, atoms, batch, slab=s.edge_slab)
                r, h = _tace.images(jet, p, q.operations, s.tile, s.tile, s.return_bytes)
            force = jet.forces.cpu().numpy()
            info.update(
                angular="native checkpoint buffers promoted to FP64",
                updated_buffers=b.constants[0],
                max_buffer_delta=b.constants[1],
                torch_default_dtype="torch.float64",
                plan=p.cost(2304),
            )
            packages = ("tace", "e3nn")
        else:
            types = torch.tensor([b.species[z] for z in crystal.numbers], device=b.device)
            with default_dtype(torch.float64), torch.jit.optimized_execution(False):
                if b.name == "mace":
                    from . import _omat

                    if q.density is None:
                        jet = _omat.Shared(b, crystal, types, p)
                        r, h = _omat.images(jet, p, q.operations, s.tile, s.return_bytes)
                    else:
                        jet, r, h = q.density.build(b, crystal, q, types)
                        info.update(q.density.metadata)
                    info.update(mace_engine="omat", diagonal_readout=True, serial_seeds=True)
                else:
                    from . import _affine

                    jet = _affine.tape(b, crystal, p, types, q.operations)
                    r, h = _affine.images(
                        jet, p, s.tile, s.angular_rows, s.return_bytes, q.receiver
                    )
                    if q.receiver is not None:
                        info.update(fused_scatter=q.details["fused_scatter"])
            force = jet.forces
            packages = (*b.packages, *b.dependencies)
            info.update(plan=p.cost())
        info.update(
            energy_eV=jet.energy,
            versions={k: version(k) for k in (*packages, "torch", "ase", "matscipy")},
        )
        return IFCs(crystal, r, h, info, force)


def forecast(atoms, backend):
    """Strict minimum/preferred CUDA estimates before differentiation."""
    from mosaic._accelerate import Unsupported
    from mosaic._accelerate.eligibility import check
    from mosaic.ifc import Crystal

    crystal = atoms if isinstance(atoms, Crystal) else Crystal.from_ase(atoms)
    try:
        check(backend)
    except Unsupported as exc:
        raise Unavailable(str(exc)) from exc
    if backend.device.type != "cuda":
        raise Unavailable("NVIDIA CUDA device required")
    with torch.cuda.device(backend.device):
        return Planner(backend, "cuda", None, None).forecast(crystal)
