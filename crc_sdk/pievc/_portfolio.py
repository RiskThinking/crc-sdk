"""Large Portfolio tier: score Consequence once per archetype, inherit per asset.

With many assets the asset x element x indicator matrix is too big to score row by row
in a workshop. The portfolio tier groups it into **archetypes** -- (asset_type,
element_id, indicator) -- and the workshop scores Exposure and Consequence once per
archetype.

The archetype table has the same columns as the worksheet, so the same xlsx round-trip,
validation and scoring apply (``outputs/archetypes.xlsx`` <-> ``archetypes.parquet``).
Its Likelihood per period is the **worst** member asset's (so the archetype's triage is
the worst case), and ``L_sensitivity`` shows how Likelihood is spread over the members.

The asset-level worksheet's human columns are then derived, never edited directly:

    human inputs = archetype inputs, overlaid with asset_overrides.csv (row_id + any
                   human column; blank = inherit)

Edits made in the asset-level workbook and imported in the portfolio tier are written
to ``asset_overrides.csv``. An override that sets a Consequence must carry its own
rationale.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import pandas as pd

from ._enums import ProjectFile
from ._project import Project, ProjectError
from ._worksheet import Validation, _blank, build_worksheet, human_columns, score

ARCHETYPES_PATH = ProjectFile.ARCHETYPES.value
ARCHETYPES_XLSX = ProjectFile.ARCHETYPES_WORKBOOK.value
OVERRIDES_FILE = ProjectFile.ASSET_OVERRIDES.value
PREFIX = "A:"


def archetype_id(asset_type: str, element_id: str, indicator_id: str) -> str:
    """Archetype key. element_id (not element_type) keeps e.g. a plant's process
    trains and its inflow interface apart; the element library uses the same ids for
    every asset of a class, so library-generated elements group across assets."""
    return f"{PREFIX}{asset_type or 'unspecified'}|{element_id}|{indicator_id}"


def is_archetype_table(row_ids: Iterable[str | None]) -> bool:
    ids = [str(r) for r in row_ids if r is not None]
    return bool(ids) and all(r.startswith(PREFIX) for r in ids)


def with_archetype_ids(project: Project, ws: pd.DataFrame) -> pd.Series:
    types = {a.asset_id: a.asset_type for a in project.assets}
    return pd.Series(
        [
            archetype_id(types[a], e, i)
            for a, e, i in zip(ws.asset_id, ws.element_id, ws.indicator_id)
        ],
        index=ws.index,
    )


# --------------------------------------------------------------------------- build
def build_archetypes(
    project: Project, ws: pd.DataFrame, previous: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One worksheet-shaped row per archetype; human inputs carried from
    ``previous``."""
    ch = project.charter
    periods = ch.period_labels()
    dims = ch.scoring.consequence_dimensions
    types = {a.asset_id: a.asset_type for a in project.assets}
    w = ws.copy()
    w["_arch"] = with_archetype_ids(project, w)
    rows = []
    for aid, g in w.groupby("_arch", sort=True):
        first = g.iloc[0]
        assets = sorted(g.asset_id.unique())
        r = {
            "row_id": aid,
            "asset_id": types[first.asset_id] or "unspecified",
            "asset_name": f"{len(assets)} assets: "
            + ", ".join(assets[:6])
            + (" …" if len(assets) > 6 else ""),
            "element_id": first.element_id,
            "element_name": g.element_name.mode().iloc[0],
            "element_category": first.element_category,
            "element_type": first.element_type,
            "indicator_id": first.indicator_id,
            "indicator": first.indicator,
            "hazard": first.hazard,
            "exposure_default": first.exposure_default,
            "exposure": first.exposure_default,
            "exposure_note": "",
        }
        spread = []
        for p in periods:
            L = pd.to_numeric(g[f"L_{p}"], errors="coerce")
            r[f"P_{p}"] = pd.to_numeric(g[f"P_{p}"], errors="coerce").max()
            r[f"L_{p}"] = int(L.max()) if L.notna().any() else pd.NA
            if L.notna().any() and L.min() != L.max():
                counts = L.dropna().astype(int).value_counts().sort_index()
                spread.append(
                    f"{p}: " + " ".join(f"L{k}×{v}" for k, v in counts.items())
                )
        missing = int(pd.to_numeric(g[f"L_{periods[0]}"], errors="coerce").isna().sum())
        if missing:
            spread.append(f"{missing} assets without data")
        r["L_sensitivity"] = "; ".join(spread)
        for d in dims:
            r[f"C_{d}"] = pd.NA
        r["rationale"], r["workshop_notes"] = "", ""
        rows.append(r)
    arch = pd.DataFrame(rows)
    if previous is not None and len(previous):
        hcols = [c for c in human_columns(project) if c in previous.columns]
        prev = previous.set_index("row_id")[hcols]
        arch = arch.set_index("row_id")
        keep = arch.index.isin(prev.index)
        for c in hcols:
            arch[c] = arch[c].astype(object)
        arch.loc[keep, hcols] = prev.loc[arch.index[keep], hcols].values
        # Same rule as build_worksheet(): exposure is carried only where the
        # workshop overrode the pre-screen; otherwise it follows the current
        # exposure matrix.
        if "exposure" in hcols:
            old = previous.set_index("row_id")
            if "exposure_default" in old.columns:
                overridden = (
                    old["exposure"].astype(str).str.strip().str.upper()
                    != old["exposure_default"].astype(str)
                ).reindex(arch.index, fill_value=False)
            else:
                overridden = pd.Series(False, index=arch.index)
            arch["exposure"] = arch["exposure"].where(
                overridden.astype(bool), arch["exposure_default"]
            )
        arch = arch.reset_index()
    return score(project, arch)


# --------------------------------------------------------------------------- overrides
def load_overrides(project: Project) -> pd.DataFrame:
    f = project.root / OVERRIDES_FILE
    hcols = human_columns(project)
    if not f.exists():
        return pd.DataFrame(columns=["row_id"] + hcols)
    df = pd.read_csv(f, dtype=str).fillna("")
    bad = set(df.columns) - {"row_id"} - set(hcols)
    if "row_id" not in df.columns or bad:
        raise ProjectError(
            f"{OVERRIDES_FILE}: columns must be row_id + any of {hcols}"
            + (f" (unknown {sorted(bad)})" if bad else "")
        )
    for c in hcols:
        if c not in df:
            df[c] = ""
    if df.row_id.duplicated().any():
        raise ProjectError(
            f"{OVERRIDES_FILE}: duplicate row_id "
            f"{df.row_id[df.row_id.duplicated()].tolist()[:5]}"
        )
    return df[["row_id"] + hcols]


def record_overrides(project: Project, applied: list[tuple[str, str, str, str]]) -> int:
    """Write asset-level workbook edits (row, column, old, new) to the overrides
    file."""
    ov = load_overrides(project).set_index("row_id")
    for rid, col, _old, new in applied:
        if rid not in ov.index:
            ov.loc[rid] = ""
        ov.at[rid, col] = new
    ov.reset_index().rename(columns={"index": "row_id"}).to_csv(
        project.root / OVERRIDES_FILE, index=False
    )
    return len(applied)


def apply(
    project: Project, ws: pd.DataFrame, arch: pd.DataFrame
) -> tuple[pd.DataFrame, Validation]:
    """Asset-level worksheet with human inputs = archetype ⊕ overrides, rescored."""
    hcols = human_columns(project)
    dims = project.charter.scoring.consequence_dimensions
    v = Validation()
    out = ws.copy()
    for c in hcols:
        out[c] = out[c].astype(object)
    a = arch.set_index("row_id")[hcols]
    ids = with_archetype_ids(project, out)
    have = ids.isin(a.index)
    out.loc[have, hcols] = a.loc[ids[have], hcols].values
    ov = load_overrides(project)
    unknown = sorted(set(ov.row_id) - set(out.row_id))
    if unknown:
        v.errors.append(f"{OVERRIDES_FILE}: unknown row_id {unknown[:5]}")
    o = ov[ov.row_id.isin(out.row_id)].set_index("row_id")
    pos = {rid: i for i, rid in enumerate(out.row_id)}
    for rid, r in o.iterrows():
        sets_c = any(not _blank(r[f"C_{d}"]) for d in dims)
        if sets_c and _blank(r["rationale"]):
            v.errors.append(
                f"{rid}: asset override sets Consequence without its own rationale"
            )
        for c in hcols:
            if not _blank(r[c]):
                out.iat[pos[rid], cast(int, out.columns.get_loc(c))] = r[c]
    out["exposure"] = out["exposure"].map(lambda x: str(x).strip().upper())
    return score(project, out), v


def overridden_rows(project: Project) -> set[str]:
    return set(load_overrides(project).row_id)


# --------------------------------------------------------------------------- summaries
def by_class(project: Project, ws: pd.DataFrame) -> pd.DataFrame:
    """Triage band counts per asset type (scored rows)."""
    from ._scales import Scoring

    order = Scoring(project.charter.scoring).band_order()
    types = {a.asset_id: a.asset_type or "unspecified" for a in project.assets}
    s = ws[ws.status == "scored"].assign(asset_type=ws.asset_id.map(types))
    if s.empty:
        return pd.DataFrame()
    t = pd.crosstab(s.asset_type, s.triage).reindex(columns=order[::-1], fill_value=0)
    t["assets"] = s.groupby("asset_type").asset_id.nunique()
    return t.reset_index()


def by_hazard(project: Project, ws: pd.DataFrame) -> pd.DataFrame:
    from ._scales import Scoring

    order = Scoring(project.charter.scoring).band_order()
    s = ws[ws.status == "scored"]
    if s.empty:
        return pd.DataFrame()
    t = pd.crosstab(s.hazard, s.triage).reindex(columns=order[::-1], fill_value=0)
    t["assets affected"] = (
        s[s.triage == order[-1]]
        .groupby("hazard")
        .asset_id.nunique()
        .reindex(t.index)
        .fillna(0)
        .astype(int)
    )
    return t.reset_index()


def asset_ranking(project: Project, ws: pd.DataFrame) -> pd.DataFrame:
    """Assets ranked by number of rows in the top band, then the next, then worst R."""
    from ._scales import Scoring

    ch = project.charter
    order = Scoring(ch.scoring).band_order()[::-1]
    periods = ch.period_labels()
    s = ws[ws.status == "scored"].copy()
    if s.empty:
        return pd.DataFrame()
    s["worst_R"] = s[[f"R_{p}" for p in periods]].max(axis=1)
    names = {a.asset_id: a.name for a in project.assets}
    types = {a.asset_id: a.asset_type for a in project.assets}
    t = pd.crosstab(s.asset_id, s.triage).reindex(columns=order, fill_value=0)
    t["worst_R"] = s.groupby("asset_id").worst_R.max().astype(int)
    t = t.sort_values(order + ["worst_R"], ascending=False).reset_index()
    t.insert(1, "name", t.asset_id.map(names))
    t.insert(2, "type", t.asset_id.map(types))
    return t


# --------------------------------------------------------------------------- assembly
def assemble(
    project: Project, profile: pd.DataFrame, previous: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame | None, Validation, list[str]]:
    """The worksheet as `pievc worksheet` builds it from the current inputs.

    Returns (worksheet, archetypes or None, validation, notes). Other tiers carry
    human inputs over from ``previous``; the portfolio tier derives them from the
    saved archetypes and ``asset_overrides.csv``.
    """
    if project.charter.tier != "portfolio":
        ws, notes = build_worksheet(project, profile, previous)
        return ws, None, Validation(), notes
    ws, notes = build_worksheet(project, profile, None)
    f = project.root / ARCHETYPES_PATH
    arch = build_archetypes(project, ws, pd.read_parquet(f) if f.exists() else None)
    ws, v = apply(project, ws, arch)
    return ws, arch, v, notes
