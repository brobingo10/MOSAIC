"""Build image-resolved IFCs from a trusted, live ASE calculator.

The calculator supplies a native energy and its selections. No calculator
evaluation, file lookup or serialization of the calculator is involved.
"""

import sys
from importlib.metadata import version

from ._registry import ADAPTERS
from .backends import load_backend
from .ifc import Backend, Crystal, IFCs, calculate

__all__ = ["backend_from_calculator", "from_ase", "inspect_calculator"]

_CLASSES = {
    "mace": ("mace.calculators.mace", "MACECalculator", "MagneticMACECalculator"),
    "nequip": ("nequip.integrations.ase", "NequIPCalculator"),
    "sevennet": ("sevenn.calculator", "SevenNetCalculator", "SevenNetD3Calculator"),
    "chgnet": ("chgnet.model.dynamics", "CHGNetCalculator"),
}
_OPTIONS = (
    "device",
    "engine",
    "acceleration",
    "tile",
    "row_batch",
    "workspace_bytes",
    "host_table_limit",
)


def _family(calculator):
    # The defining module of a live calculator is already loaded. Importing
    # unrelated ML packages can change global state or load incompatible e3nn.
    for family, (module, primary, *variants) in _CLASSES.items():
        source = sys.modules.get(module)
        if source is None:
            continue
        for name in (primary, *variants):
            if vars(source).get(name) in type(calculator).__mro__:
                return family, vars(source)[primary]
    return None, None


def _options(family):
    if family is None:
        return []
    # The NequIP calculator already contains the selected single model.
    return [*_OPTIONS, *(k for k in ADAPTERS[family].options if k != "model_key")]


def backend_from_calculator(calculator, **options) -> Backend:
    """Snapshot the installed calculator as a reusable, native MOSAIC backend.

    The private model defaults to CPU and FP64. Pass device= to place it
    elsewhere. Engine and acceleration options follow the named load_backend
    route. A supplied head, modal or species_map must agree with the calculator.
    Reconvert after fitting new weights or changing the calculator's settings.
    """
    if calculator is None:
        raise ValueError("attach a supported ASE calculator to atoms.calc or pass calculator=")
    family, cls = _family(calculator)
    if family is None:
        raise ValueError(
            "unsupported ASE calculator or combination of energy terms. Use a single native "
            "MACE, NequIP, SevenNet or CHGNet calculator. For a custom local energy use "
            "mosaic.load_backend with the original differentiable model and all corrections."
        )
    if type(calculator) is not cls:
        raise ValueError(
            f"cannot reproduce additional terms in {type(calculator).__name__}. "
            f"Only the unmodified {cls.__name__} local energy is supported."
        )
    invalid = options.keys() - set(_options(family))
    if invalid:
        raise ValueError(
            f"unsupported calculator options {sorted(invalid)}. The live calculator selects "
            "the model. To change the source use mosaic.load_backend instead."
        )

    import torch

    from ._ase_calculators import extract
    from ._trained import default_dtype

    # This scope also covers failures during native model copying and imports.
    with default_dtype(torch.get_default_dtype()):
        try:
            model, selection, details = extract(family, calculator)
            for key, value in selection.items():
                if key in options and options[key] != value:
                    raise ValueError(f"{key} conflicts with the live {cls.__name__} selection")
                options[key] = value
            backend = load_backend(family, model=model, **options)
            if family == "chgnet" and details["on_isolated_atoms"] == "error":
                from ._accelerate.policy import configure

                # Keep the calculator's strict graph requirement on reuse.
                # The planner captures this flag in its model signature.
                backend.requires_neighbors = True
                configure(
                    backend,
                    backend.acceleration,
                    options.get("workspace_bytes"),
                    options.get("host_table_limit"),
                )
        except (
            AttributeError,
            TypeError,
            KeyError,
            IndexError,
            AssertionError,
            StopIteration,
        ) as exc:
            raise ValueError(
                f"incompatible {cls.__name__} configuration ({exc}). "
                "Use the original eager model with mosaic.load_backend."
            ) from exc
    backend.source["ase_calculator"] = {
        "class": cls.__name__,
        "version": version(ADAPTERS[family].package or family),
        "selection": selection,
        "energy_unit": "eV",
        "length_unit": "Angstrom",
        **details,
    }
    return backend


def inspect_calculator(calculator) -> dict:
    """Check conversion on CPU without evaluating a structure or calling ASE.

    Returns plain data including family, supported, options and reason. This
    validates the architecture on a temporary private copy. Use plan with a
    converted backend to check a specific structure and execution policy.
    """
    family, _ = _family(calculator)
    report = {"family": family, "options": _options(family)}
    try:
        backend = backend_from_calculator(calculator)
    except (ValueError, ImportError, RuntimeError) as exc:
        return dict(report, supported=False, reason=str(exc))
    architecture = backend.describe()
    return dict(
        report,
        supported=True,
        reason=None,
        calculator=architecture.pop("ase_calculator"),
        architecture=architecture,
    )


def from_ase(atoms, *, calculator=None, **options) -> IFCs:
    """Calculate unconstrained IFCs using calculator= or, by default, atoms.calc.

    An explicit calculator takes precedence without replacing the attachment.
    Requires a fully periodic ASE Atoms. See backend_from_calculator for options.
    """
    try:
        from ase import Atoms
    except ImportError as exc:
        raise ImportError(
            "from_ase requires ASE. Install the matching MOSAIC model extra."
        ) from exc

    if not isinstance(atoms, Atoms):
        raise TypeError("from_ase expects an ASE Atoms object")
    crystal = Crystal.from_ase(atoms)
    backend = backend_from_calculator(atoms.calc if calculator is None else calculator, **options)
    return calculate(crystal, backend)
