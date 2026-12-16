# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Adapter registry keyed by CLI name."""

from .r_livit import RLiViTAdapter

ADAPTERS = {"r_livit": RLiViTAdapter}

__all__ = ["ADAPTERS"]
