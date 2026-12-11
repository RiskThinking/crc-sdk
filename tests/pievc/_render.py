"""Load the reporting examples (examples/pievc/*.py) for tests.

The example is not an importable package, so it is loaded from its file instead of
being put on ``sys.path``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Protocol

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "pievc"


class Render(Protocol):
    def __call__(
        self,
        root: str | Path,
        gate: str = ...,
        docx: bool = ...,
        dashboard: bool | None = ...,
    ) -> list[Path]: ...


def _load() -> Render:
    spec = importlib.util.spec_from_file_location(
        "pievc_example_render", EXAMPLES / "render.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function: Render = module.render
    return function


render = _load()


def load_example(name: str) -> ModuleType:
    """Load another example module (e.g. ``reports``) from its file."""
    spec = importlib.util.spec_from_file_location(
        f"pievc_example_{name}", EXAMPLES / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reports = load_example("reports")
