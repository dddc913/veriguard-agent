"""VeriGuard-Agent core package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("veriguard-agent")
except PackageNotFoundError:
    __version__ = "3.1.0"

__all__ = ["__version__"]
