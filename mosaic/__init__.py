"""MOSAIC public interface. Only NumPy is needed for stored force constants."""

from .backends import BACKENDS, execution_summary, load_backend, plan
from .checkpoints import identify
from .conversion import convert_model
from .ifc import Backend, Crystal, IFCs, calculate, mesh, path
from .validation import validate

__version__ = "0.7.2"
__all__ = [
    "BACKENDS",
    "Backend",
    "Crystal",
    "IFCs",
    "calculate",
    "convert_model",
    "execution_summary",
    "from_ase",
    "identify",
    "load_backend",
    "mesh",
    "path",
    "plan",
    "validate",
]


def __getattr__(name):
    if name == "from_ase":
        from .ase_bridge import from_ase

        return from_ase
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
