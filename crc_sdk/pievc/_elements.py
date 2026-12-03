"""Step 2a: expand asset-class element templates into elements.csv.

Templates live in ``templates/element_library.yaml`` (or a project-local
``element_library.yaml``). The row key is (asset_id, element_id); element ids repeat
across assets by design so the matrix can be compared across a portfolio.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path

import pandas as pd
import yaml

from ._enums import Tier
from ._models import Asset

# One element template: element_id, name, category, element_type, failure_modes (str)
# and hlsg (bool: part of the High Level Screening subset).
ElementTemplate = dict[str, str | bool]

ELEMENT_COLUMNS = [
    "asset_id",
    "element_id",
    "name",
    "category",
    "element_type",
    "design_threshold",
    "failure_modes",
]


def _flatten(
    items: Sequence[ElementTemplate | Sequence[ElementTemplate]] | None,
) -> list[ElementTemplate]:
    out: list[ElementTemplate] = []
    for it in items or []:
        if isinstance(it, dict):
            out.append(it)
        else:  # YAML alias of a shared block (e.g. *common)
            out.extend(_flatten(it))
    return out


def load_library(
    project_root: Path | None = None,
) -> dict[str, list[ElementTemplate]]:
    local = Path(project_root) / "element_library.yaml" if project_root else None
    if local is not None and local.exists():
        raw: dict[str, list[ElementTemplate]] = yaml.safe_load(
            local.read_text(encoding="utf-8")
        )
    else:
        raw = yaml.safe_load(
            (
                resources.files("crc_sdk.pievc") / "templates" / "element_library.yaml"
            ).read_text(encoding="utf-8")
        )
    return {k: _flatten(v) for k, v in raw.items() if not k.startswith("_")}


def expand_elements(
    assets: Sequence[Asset],
    existing: pd.DataFrame | None,
    library: Mapping[str, list[ElementTemplate]],
    tier: Tier | str,
) -> tuple[pd.DataFrame, list[str]]:
    """Add template elements for assets that have none. Returns (elements, notes)."""
    existing = (
        existing if existing is not None else pd.DataFrame(columns=ELEMENT_COLUMNS)
    )
    have = set(existing["asset_id"].astype(str)) if len(existing) else set()
    rows: list[ElementTemplate] = []
    notes: list[str] = []
    for a in assets:
        if a.asset_id in have:
            continue
        tpl = library.get(a.asset_type)
        if not tpl:
            notes.append(
                f"{a.asset_id}: no element template for asset_type "
                f"{a.asset_type!r} (known: {sorted(library)}); add rows by hand"
            )
            continue
        chosen = [e for e in tpl if tier != "hlsg" or e.get("hlsg", False)]
        for e in chosen:
            rows.append(
                {
                    "asset_id": a.asset_id,
                    "element_id": e["element_id"],
                    "name": e["name"],
                    "category": e.get("category", "physical"),
                    "element_type": e["element_type"],
                    "design_threshold": "",
                    "failure_modes": e.get("failure_modes", ""),
                }
            )
        notes.append(
            f"{a.asset_id}: added {len(chosen)} {a.asset_type} elements "
            f"({'HLSG subset' if tier == 'hlsg' else 'full set'})"
        )
    out = (
        pd.concat(
            [existing, pd.DataFrame(rows, columns=ELEMENT_COLUMNS)], ignore_index=True
        )
        if rows
        else existing
    )
    return out[
        [c for c in ELEMENT_COLUMNS if c in out.columns]
        + [c for c in out.columns if c not in ELEMENT_COLUMNS]
    ], notes
