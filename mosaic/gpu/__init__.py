"""Optional CUDA planning and checked FP64 spectrum operations."""

from ._fourier import PreparedSpectrum
from ._runtime import Unavailable
from ._spectrum import Spectrum, frequencies


def forecast(atoms, backend):
    """Inspect preferred and minimum costs of an eligible CUDA build."""
    from ._build import forecast as estimate

    return estimate(atoms, backend)


__all__ = ["PreparedSpectrum", "Spectrum", "Unavailable", "forecast", "frequencies"]
