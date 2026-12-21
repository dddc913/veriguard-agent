"""VeriGuard-Agent core package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("veriguard-agent")
except PackageNotFoundError:
    __version__ = "3.1.0"

if TYPE_CHECKING:
    from veriguard.safeguard import Safeguard, SafeguardResult

__all__ = ["Safeguard", "SafeguardResult", "__version__"]


def __getattr__(name: str) -> Any:
    """Lazy top-level exports so `import veriguard` remains instantaneous."""
    if name in ("Safeguard", "SafeguardResult"):
        from veriguard.safeguard import Safeguard, SafeguardResult

        return Safeguard if name == "Safeguard" else SafeguardResult
    raise AttributeError(f"module 'veriguard' has no attribute {name!r}")
