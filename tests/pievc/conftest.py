"""Collect the PIEVC tests only where the ``pievc`` extra is installed."""

from __future__ import annotations

from importlib.util import find_spec

_EXTRA = ("pandas", "pydantic", "yaml", "openpyxl")

collect_ignore_glob = (
    [] if all(find_spec(name) is not None for name in _EXTRA) else ["*.py"]
)
