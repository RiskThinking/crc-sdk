"""The climate profile -- indicator probability and Likelihood per asset.

For every (indicator, period) the hazard source's window is resolved (baseline =
earliest window unless the source serves the exact baseline period), quantiles are
pulled once per variable/window for all assets, and each asset's annual probability of
the indicator condition is scored on the charter's Likelihood scale.

Likelihood sensitivity (feeds the Data Sufficiency report) brackets each score with:

* ``edge``  -- P x (1 +/- band_margin): is the score sitting on a band boundary?
* ``time``  -- the neighbouring source windows (charter.sufficiency.temporal_neighbours)
* ``space`` -- the six neighbouring H3 r5 cells (charter.sufficiency.spatial_ring)

Output (long, one row per asset x indicator x period):
    asset_id, indicator_id, variable, period, window, support_id, median, units,
    p_annual, return_period, likelihood, p_lo, p_hi, likelihood_lo, likelihood_hi,
    sensitivity, flags
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ._enums import ProjectFile
from ._hazard import HazardSource, Window, resolve_window
from ._indicators import FloatArray, indicator_probability
from ._models import Asset, Indicator
from ._project import Project, ProjectError, h3_center, h3_ring
from ._scales import Scoring
from ._variables import canonical_threshold, info, normalise

log = logging.getLogger(__name__)

PROFILE_COLUMNS = [
    "asset_id",
    "indicator_id",
    "variable",
    "period",
    "window",
    "support_id",
    "median",
    "units",
    "p_annual",
    "return_period",
    "likelihood",
    "p_lo",
    "p_hi",
    "likelihood_lo",
    "likelihood_hi",
    "sensitivity",
    "flags",
]


@dataclass
class Curve:
    q: FloatArray
    v: FloatArray  # canonical units
    support_id: str
    notes: list[str]


class _Puller:
    """Pull + normalise quantile curves, memoised per (variable, window, point set)."""

    def __init__(
        self,
        source: HazardSource,
        scenario: str,
        qs: Sequence[float],
        dedupe: bool = False,
    ) -> None:
        self.source, self.scenario, self.qs = source, scenario, qs
        self.dedupe = dedupe
        self.memo: dict[tuple[str, str, tuple[str, ...]], dict[str, Curve]] = {}
        self.points_pulled = 0

    def curves(
        self, assets: list[Asset], variable: str, window: Window
    ) -> dict[str, Curve]:
        """Curves keyed by asset_id. With ``dedupe`` the source is queried once per
        distinct H3 r5 cell (at the cell centre) and every asset in the cell
        shares it; assets the cell query does not cover are queried directly."""
        if not self.dedupe:
            return self._pull(assets, variable, window)
        cells: dict[str, Asset] = {}
        for a in assets:
            cell = _cell(a)
            if cell not in cells:
                lat, lon = h3_center(cell)
                cells[cell] = Asset(
                    asset_id=f"cell:{cell}", lat=lat, lon=lon, h3_r5=cell
                )
        got = self._pull(
            sorted(cells.values(), key=lambda x: x.asset_id), variable, window
        )
        out = {
            a.asset_id: got[f"cell:{a.h3_r5}"]
            for a in assets
            if f"cell:{a.h3_r5}" in got
        }
        # A source keyed by asset (e.g. a table with an asset_id column) cannot
        # answer for a cell stand-in: pull those assets individually.
        missing = [a for a in assets if a.asset_id not in out]
        if missing:
            out.update(self._pull(missing, variable, window))
        return out

    def _pull(
        self, assets: list[Asset], variable: str, window: Window
    ) -> dict[str, Curve]:
        key = (variable, str(window), tuple(a.asset_id for a in assets))
        if key in self.memo:
            return self.memo[key]
        log.info("pulling %s %s for %d points", variable, window, len(assets))
        self.points_pulled += len(assets)
        df = self.source.quantiles(assets, variable, self.scenario, window, self.qs)
        out: dict[str, Curve] = {}
        for aid, sub in df.groupby("asset_id"):
            sub = sub.sort_values("q")
            if len(sub) < 2:
                continue
            v, notes = normalise(variable, sub["value"].to_numpy())
            out[str(aid)] = Curve(
                sub["q"].to_numpy(dtype=float),
                v,
                str(sub["support_id"].iloc[0]),
                notes,
            )
        self.memo[key] = out
        return out


def _period_window(
    windows: list[Window], project: Project, period: str
) -> tuple[Window | None, list[str]]:
    ch = project.charter
    if not windows:
        return None, [f"no data for scenario {ch.scenario}"]
    if period == ch.baseline.label:
        b0, b1 = ch.baseline.period
        exact = [w for w in windows if (w.start, w.end) == (b0, b1)]
        if exact:
            return exact[0], []
        if ch.baseline.source_period == "exact":
            return None, [f"source has no exact baseline window {b0}-{b1}"]
        w, _ = resolve_window(windows, None)
        return w, [f"baseline proxy: {w} used for {b0}-{b1}"]
    return resolve_window(windows, int(period))


def _neighbours(windows: list[Window], w: Window) -> list[Window]:
    ws = sorted(windows, key=lambda x: (x.start, x.end))
    i = ws.index(w)
    return [ws[j] for j in (i - 1, i + 1) if 0 <= j < len(ws)]


CURVES_FILE = ProjectFile.HAZARD_CURVES.value
CURVE_COLUMNS = ["asset_id", "variable", "period", "window", "q", "value"]


def _cell(a: Asset) -> str:
    """The asset's H3 r5 cell (Project.load fills it from lat/lon)."""
    if not a.h3_r5:
        raise ValueError(f"asset {a.asset_id} has no H3 r5 cell")
    return a.h3_r5


def build_profile(
    project: Project,
    source: HazardSource,
    curves_out: list[pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (profile dataframe, run notes).

    If ``curves_out`` is a list, the per-asset quantile curves (canonical units) are
    appended to it as frames; the engineering analysis reads loads at design return
    periods from them.
    """
    ch = project.charter
    scoring = Scoring(ch.scoring)
    margin = ch.sufficiency.band_margin
    pull = _Puller(source, ch.scenario, ch.hazard.quantiles, dedupe=ch.dedupe)
    notes: list[str] = []
    rows: list[dict[str, str | float | int | None]] = []

    # spatial ring: one pseudo-asset per distinct neighbouring cell
    ring_of: dict[str, list[str]] = {}
    ring_assets: list[Asset] = []
    if ch.sufficiency.spatial_ring:
        cells: set[str] = set()
        for a in project.assets:
            ring = h3_ring(_cell(a))
            ring_of[a.asset_id] = [f"cell:{x}" for x in ring]
            cells.update(ring)
        for cell in sorted(cells):
            lat, lon = h3_center(cell)
            ring_assets.append(
                Asset(asset_id=f"cell:{cell}", lat=lat, lon=lon, h3_r5=cell)
            )

    by_var: dict[str, list[Indicator]] = defaultdict(list)
    for ind in project.indicators:
        by_var[ind.variable].append(ind)

    for variable, inds in by_var.items():
        vi = info(variable)
        # Thresholds in the variable's canonical units (Project.load has already
        # rejected units that cannot be converted).
        thr = {
            ind.indicator_id: canonical_threshold(variable, ind.threshold, ind.units)
            for ind in inds
        }
        for ind in inds:
            if vi.units and ind.units != vi.units:
                notes.append(
                    f"{ind.indicator_id}: threshold {ind.threshold:g} {ind.units} "
                    f"converted to {thr[ind.indicator_id]:g} {vi.units}"
                )
        windows = source.windows(variable, ch.scenario)
        for period in ch.period_labels():
            window, wflags = _period_window(windows, project, period)
            if window is None:
                notes.extend(f"{variable}@{period}: {f}" for f in wflags)
                rows += [
                    _empty(a.asset_id, ind, period, "no window")
                    for ind in inds
                    for a in project.assets
                ]
                continue
            curves = pull.curves(project.assets, variable, window)
            alt_t = (
                [
                    pull.curves(project.assets, variable, nw)
                    for nw in _neighbours(windows, window)
                ]
                if ch.temporal_check
                else []
            )
            alt_s = pull._pull(ring_assets, variable, window) if ring_assets else {}
            if curves_out is not None:
                for aid, cv in curves.items():
                    curves_out.append(
                        pd.DataFrame(
                            {
                                "asset_id": aid,
                                "variable": variable,
                                "period": period,
                                "window": str(window),
                                "q": cv.q,
                                "value": cv.v,
                            }
                        )
                    )
            for a in project.assets:
                c = curves.get(a.asset_id)
                if c is None:
                    rows += [
                        _empty(a.asset_id, ind, period, "no coverage", str(window))
                        for ind in inds
                    ]
                    continue
                for ind in inds:

                    def prob(cv: Curve) -> float | None:
                        try:
                            return indicator_probability(
                                cv.q,
                                cv.v,
                                ind.operator,
                                thr[ind.indicator_id],
                                variable,
                            ).p
                        except ValueError:  # a neighbour that cannot be fitted
                            return None

                    try:
                        res = indicator_probability(
                            c.q, c.v, ind.operator, thr[ind.indicator_id], variable
                        )
                    except ValueError as err:
                        rows.append(
                            _empty(a.asset_id, ind, period, str(err), str(window))
                        )
                        continue
                    L = scoring.likelihood(res.p)
                    sens = {
                        "edge": [res.p * (1 - margin), min(res.p * (1 + margin), 1.0)],
                        "time": [
                            x
                            for alt in alt_t
                            if a.asset_id in alt
                            and (x := prob(alt[a.asset_id])) is not None
                        ],
                        "space": [
                            x
                            for r in ring_of.get(a.asset_id, [])
                            if r in alt_s and (x := prob(alt_s[r])) is not None
                        ],
                    }
                    ls = [
                        x
                        for x in [L]
                        + [scoring.likelihood(p) for v in sens.values() for p in v]
                        if x is not None
                    ]
                    moved = [
                        k
                        for k, v in sens.items()
                        if any(scoring.likelihood(p) != L for p in v)
                    ]
                    # data-driven range only
                    sp = [res.p] + sens["time"] + sens["space"]
                    rows.append(
                        {
                            "asset_id": a.asset_id,
                            "indicator_id": ind.indicator_id,
                            "variable": variable,
                            "period": period,
                            "window": str(window),
                            "support_id": c.support_id,
                            "median": res.median,
                            "units": vi.units or ind.units,
                            "p_annual": res.p,
                            "return_period": res.return_period,
                            "likelihood": L,
                            "p_lo": min(sp),
                            "p_hi": max(sp),
                            "likelihood_lo": min(ls) if ls else None,
                            "likelihood_hi": max(ls) if ls else None,
                            "sensitivity": ";".join(moved),
                            "flags": ";".join(wflags + c.notes + res.flags),
                        }
                    )
    df = pd.DataFrame(rows, columns=PROFILE_COLUMNS)
    for col in ("likelihood", "likelihood_lo", "likelihood_hi"):
        df[col] = df[col].astype("Int64")
    df["sensitivity"] = df["sensitivity"].fillna("")
    if ch.temporal_check:
        notes.append("temporal sensitivity: neighbouring source windows evaluated")
    if ring_assets:
        notes.append(
            f"spatial sensitivity: {len(ring_assets)} neighbouring H3 cells evaluated"
        )
    if ch.dedupe:
        n_cells = len({a.h3_r5 for a in project.assets})
        notes.append(
            f"cell dedupe: {len(project.assets)} assets share {n_cells} H3 r5 "
            f"cells; {pull.points_pulled} point-pulls in total"
        )
    return df, notes


def _empty(
    asset_id: str, ind: Indicator, period: str, flag: str, window: str = ""
) -> dict[str, str | float | int | None]:
    return {
        "asset_id": asset_id,
        "indicator_id": ind.indicator_id,
        "variable": ind.variable,
        "period": period,
        "window": window,
        "support_id": "",
        "median": np.nan,
        "units": ind.units,
        "p_annual": np.nan,
        "return_period": np.nan,
        "likelihood": None,
        "p_lo": np.nan,
        "p_hi": np.nan,
        "likelihood_lo": None,
        "likelihood_hi": None,
        "sensitivity": "",
        "flags": flag,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Inputs that change the profile (elements / exposure matrix only affect the worksheet).
PROFILE_INPUTS = ("charter.yaml", "assets.csv", "indicators.yaml")
META_FILE = "climate_profile.meta.json"


def profile_inputs(project: Project) -> tuple[str, ...]:
    """Project files a profile is built from. A table hazard source counts too,
    so replacing it in place makes the profile out of date."""
    h = project.charter.hazard
    table = (h.table_path,) if h.source == "table" and h.table_path else ()
    return PROFILE_INPUTS + table


def check_source_version(project: Project, data_version: str) -> None:
    """Raise if a table ``data_version`` does not name the hazard table now
    configured.

    A table source records the checksum of the bytes it loaded. If the file was
    replaced since, the profile was built from a snapshot that is no longer the
    project's input and must not be published as current.
    """
    h = project.charter.hazard
    if h.source != "table" or not h.table_path or not data_version.startswith("table:"):
        return  # not built by a TableSource: nothing to compare
    path = project.root / h.table_path
    now = _sha256(path) if path.exists() else "<absent>"
    if not data_version.endswith(f":sha256:{now}"):
        raise ProjectError(
            f"hazard table {h.table_path} changed while the profile was being "
            f"built (profile data {data_version!r}, file now sha256:{now}); "
            "run `pievc profile` again"
        )


def check_inputs_unchanged(project: Project) -> None:
    """Raise if a profile input changed on disk or in memory since ``project``
    was loaded."""
    project.check_snapshot(profile_inputs(project))


def write_profile(
    project: Project,
    profile: pd.DataFrame,
    data_version: str,
    curves: list[pd.DataFrame] | None = None,
) -> None:
    """Persist the profile, its hazard curves and its metadata as one generation.

    All three are written to staging files first and only then moved into place,
    metadata last. The metadata records each file's checksum, so a run that fails
    part way leaves the previous generation current, or none, never a profile
    paired with another run's curves. ``curves=None`` removes the curves file, so
    the engineering analysis never reads the curves of another profile. A
    table-sourced profile is refused if the table file no longer matches the
    snapshot it was built from.
    """
    check_source_version(project, data_version)
    check_inputs_unchanged(project)
    out = {
        "profile": project.profile_path,
        "curves": project.root / CURVES_FILE,
        "meta": project.out / META_FILE,
    }
    staged = {
        k: v.with_name(f".{v.name}.{uuid.uuid4().hex}.tmp") for k, v in out.items()
    }
    try:
        profile.to_parquet(staged["profile"], index=False)
        if curves is not None:
            frame = (
                pd.concat(curves, ignore_index=True)
                if curves
                else pd.DataFrame(columns=CURVE_COLUMNS)
            )
            frame.to_parquet(staged["curves"], index=False)
        meta = {
            # The inputs the profile was built from, as loaded into ``project``.
            "profile_inputs": project._loaded_hash(profile_inputs(project)),
            "data_version": data_version,
            "profile_sha256": _sha256(staged["profile"]),
            "curves_sha256": _sha256(staged["curves"]) if curves is not None else "",
        }
        staged["meta"].write_text(json.dumps(meta, indent=1), encoding="utf-8")
        # Checked again here, just before publishing: the profile must come
        # from the inputs and table that are on disk now.
        check_source_version(project, data_version)
        check_inputs_unchanged(project)
        _publish(
            [
                (out["curves"], staged["curves"] if curves is not None else None),
                (out["profile"], staged["profile"]),
                (out["meta"], staged["meta"]),  # last: it commits the generation
            ]
        )
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)


def _publish(plan: list[tuple[Path, Path | None]]) -> None:
    """Move staged files into place (None removes the target). Each file being
    replaced is first moved aside; if any step fails, every target is restored,
    so an error never leaves a mix of two generations. A process killed between
    the moves can leave one, which ``profile_is_current`` rejects."""
    uid = uuid.uuid4().hex
    done: list[tuple[Path, Path | None]] = []
    try:
        for target, new in plan:
            aside = target.with_name(f".{target.name}.{uid}.bak")
            if target.exists():
                os.replace(target, aside)
                done.append((target, aside))
            else:
                done.append((target, None))
            if new is not None:
                os.replace(new, target)
    except BaseException:
        # Restore every target, even if one restore fails, then re-raise.
        for target, backup in reversed(done):
            try:
                target.unlink(missing_ok=True)
                if backup is not None:
                    os.replace(backup, target)
            except OSError:
                log.exception("could not restore %s from %s", target, backup)
        raise
    for _, backup in done:
        if backup is not None:
            backup.unlink(missing_ok=True)


def profile_meta(project: Project) -> dict[str, str]:
    f = project.out / META_FILE
    if not f.exists():
        return {}
    meta: dict[str, str] = json.loads(f.read_text(encoding="utf-8"))
    return meta


def curves_are_current(project: Project) -> bool:
    """The hazard curves file is the one written with the current profile."""
    m = profile_meta(project)
    path = project.root / CURVES_FILE
    want = m.get("curves_sha256", "")
    return bool(m) and (_sha256(path) == want if path.exists() else want == "")


def profile_is_current(project: Project) -> bool:
    """The profile, its curves and its metadata are one complete generation, built
    from the current inputs and hazard table."""
    m = profile_meta(project)
    return (
        bool(m)
        and project.profile_path.exists()
        and m.get("profile_inputs") == project.file_hash(profile_inputs(project))
        and m.get("profile_sha256") == _sha256(project.profile_path)
        and curves_are_current(project)
    )
