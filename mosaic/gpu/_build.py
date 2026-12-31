"""Preflight and execution of full-list CUDA response kernels."""

from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version

import torch

from mosaic import IFCs
from mosaic import _omat as omat
from mosaic._accelerate.eligibility import PROGRAMS, Program, cuda_ifc_torch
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
    if b.name in ("mace", "nequip"):
        if not torch.version.cuda or torch.cuda.get_device_properties(dev).warp_size != 32:
            raise Unavailable("NVIDIA CUDA with 32-thread warps required")
        if not callable(getattr(torch.cuda, "get_per_process_memory_fraction", None)):
            raise Unavailable("PyTorch cannot query the CUDA allocator limit")
    elif torch.cuda.get_device_capability(dev) != (12, 0) or torch.version.cuda != "12.8":
        raise Unavailable("unqualified GPU architecture or CUDA runtime")
    if any(t.device != dev for t in (*b.model.parameters(), *b.model.buffers())):
        raise Unavailable("select the restored model device")
    program = PROGRAMS.get(b.name)
    if program not in (Program.ANGULAR, Program.DENSITY, Program.ACE):
        raise Unavailable("unqualified CUDA adapter")
    if program is Program.ACE:
        if (
            b.convention != "native"
            or b.depth != 5
            or b.model.get_cutoff() != b.cutoff
            or b.model.get_max_neighbors() != b.max_neighbors
        ):
            raise Unavailable("requires native five-layer TACE with unchanged graph settings")
    elif not b._intact():
        raise Unavailable("model changed since restoration")
    if program is Program.ANGULAR and (not b.affine or not b.center_first):
        raise Unavailable("requires affine center-first receiver steps")
    return dev


def _prefer_receiver_maps(p, ops):
    """Price the indexing separately from its mathematical eligibility."""
    from mosaic._accelerate.angular import scalar_channels

    if p.depth != 2 or len(ops) != 2:
        return False
    if all(op.endpoint.denominator is None for op in ops):
        return True
    # With receiver division the gains reproduced on compact scalar/dot
    # products with enough first-shell work. Other padded layers can still
    # use the same maps. The base and optional workspace tests follow.
    last = ops[-1].angular
    return (
        all(op.endpoint.denominator is not None for op in ops)
        and p.total[1] >= 64
        and 64 <= last.fin <= 320
        and scalar_channels(last.tp, last.paths) is not None
    )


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
        if PROGRAMS[b.name] is Program.ACE:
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
        elif PROGRAMS[b.name] is Program.DENSITY:
            # On the common PyTorch build this proof also establishes
            # the ordinary product route. Other versions have separate
            # CUDA-only qualifications and need the ordinary selector.
            reason = omat.ineligible(b, p, cuda_ifc=True)
            if reason is not None or b.product_layout != "native" or b.engine != "auto":
                raise Unavailable(reason or "unqualified MACE path")
            from ._density import DensityPlan

            if not cuda_ifc_torch(b):
                original = "omat" if omat.classic_layout(b.model) else "product"
            else:
                original = select(b, p).engine
            ops = DensityPlan(b.model)
        else:
            from ._affine import prepare

            original = select(b, p).engine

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
        if self.host_table_limit is not None:
            info["host_limit_bytes"] = self.host_table_limit
        # Plans and archived metadata are public. Never expose mutable fields
        # of a cached, context-owned module through them.
        info["cuda_runtime"] = deepcopy(module("images.cu").runtime)
        if PROGRAMS[b.name] is Program.ACE:
            module("gate.cu")
        density = receiver = None
        # Each optional method checks its additional workspace against the
        # same effective budget before allocating it. All return the same
        # dense host table. Explicit "cuda" still means original full lists.
        if self.mode == "auto":
            if PROGRAMS[b.name] is Program.DENSITY and crystal is not None:
                from . import _signed, _split

                if omat.classic_layout(b.model):
                    density = _signed.choose(b, crystal, p, budget, info)
                if density is None:
                    density = _split.choose(b, p, budget, info)
            elif PROGRAMS[b.name] is Program.ANGULAR:
                if _prefer_receiver_maps(p, ops):
                    from . import _scatter

                    receiver = _scatter.choose(b, p, ops, schedule, budget, info)
                else:
                    info["optimization_reason"] = "full lists preferred for this workload"
        # Indexing scratch supplements the base dense host estimate. Record
        # only the selected route, even after an earlier preflight rejection.
        if density is not None or receiver is not None:
            info.pop("optimization_reason", None)
        info["host_admission_bytes"] = (
            host + info.get("receiver_host_bytes", 0) + info.get("signed_host_bytes", 0)
        )
        if density is not None:
            info["cuda_route"] = "signed" if "symmetry_method" in info else "split"
        elif receiver is not None:
            info["cuda_route"] = "receiver_lists"
        else:
            info["cuda_route"] = "full_list"
            if self.mode == "cuda":
                info["optimization_reason"] = "explicit CUDA acceleration requests full lists"
            elif PROGRAMS[b.name] in (Program.DENSITY, Program.ANGULAR):
                info.setdefault("optimization_reason", "outside optional CUDA layouts")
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
            cuda_route=q.details["cuda_route"],
            derivative="joint bond derivatives and fused signed image transport",
        )
        if "optimization_reason" in q.details:
            info["optimization_reason"] = q.details["optimization_reason"]
        if PROGRAMS[b.name] is Program.ACE:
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
                if PROGRAMS[b.name] is Program.DENSITY:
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
