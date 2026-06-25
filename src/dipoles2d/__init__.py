"""DMC reproduction tools for a two-dimensional dipolar Bose system."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("astrakharchik-dipoles2d")
except PackageNotFoundError:  # pragma: no cover - editable tree before install
    __version__ = "0.0.0"

