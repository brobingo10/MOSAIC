"""Opt-in derivative cache for exact, signed, image-resolved IFCs."""

from .cache import IFCCache
from .changes import Changes, Frame, Impact, Unsupported, affected, detect

__all__ = ["Changes", "Frame", "IFCCache", "Impact", "Unsupported", "affected", "detect"]
