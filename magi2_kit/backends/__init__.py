"""Execution backends for MAGI-2 MoE inference and verification."""

from .base import Magi2Backend
from .musa import MusaBackend
from .musa_mp31 import MusaMp31Backend
from .torch_ref import TorchBackend

__all__ = ["MusaMp31Backend", "Magi2Backend", "TorchBackend", "MusaBackend"]
