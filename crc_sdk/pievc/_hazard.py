"""Hazard sources: per-asset annual-distribution quantiles for a variable and window.

Every source answers the same question -- "for these assets, what is the annual value of
<variable> at exceedance-quantile q, in window W under scenario S?" -- as a long table:

    asset_id, support_id, q, value          (value in raw source units)

Two backends:

* ``CrcOpenSource`` -- the public CRC Open release through :class:`crc_sdk.CRCOpen`.
  Arbitrary return periods are accepted, so q is sampled as T = 1 / (1 - q).
* ``TableSource``   -- a parquet/CSV of pre-computed quantiles (offline runs, tests, or
  another archive such as the obs-anchored OCN return levels).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from .._assets import Assets, PointColumns
from .._crc_open import CRCOpen
from .._dataset_schema import ReleaseReference
from .._declarations import Period
from .._evaluation_spatial import SpatialMatch
from .._inspection import Bounds
from ._models import Asset, Charter
from ._project import read_csv_ids
from ._variables import info, unit_conversion


@dataclass(frozen=True)
class Window:
    start: int
    end: int

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2

    def __str__(self) -> str:
        return f"{self.start}-{self.end}"


_Series = tuple[str, str | None, Window, Period]


class HazardSource(Protocol):
    name: str

    def data_version(self) -> str: ...
    def windows(self, variable: str, scenario: str) -> list[Window]: ...
    def quantiles(
        self,
        assets: Sequence[Asset],
        variable: str,
        scenario: str,
        window: Window,
        qs: Sequence[float],
    ) -> pd.DataFrame: ...


def resolve_window(
    windows: Sequence[Window], target: int | None
) -> tuple[Window, list[str]]:
    """Pick the window for a target year (None = earliest). Returns (window, flags)."""
    if not windows:
        raise LookupError("source serves no windows for this variable/scenario")
    ws = sorted(windows, key=lambda w: (w.start, w.end))
    if target is None:
        return ws[0], []
    w = min(ws, key=lambda w: (abs(w.mid - target), -w.start))
    flags = []
    if target > ws[-1].end:
        flags.append(f"horizon {target} beyond latest window {ws[-1]}")
    elif abs(w.mid - target) > 5:
        flags.append(f"nearest window {w} is {abs(w.mid - target):.0f} y from {target}")
    return w, flags


# --------------------------------------------------------------------------- CRC Open
class CrcOpenSource:
    name: str = "crc_open"

    def __init__(self, catalog: str | None = None) -> None:
        self.catalog = catalog
        self._series: list[_Series] | None = None
        self._release: ReleaseReference | None = None

    def _src(self) -> CRCOpen:
        # Once inspected, every read is pinned to that release, so one profile
        # never mixes two CRC Open releases.
        return CRCOpen(release=self._release, catalog=self.catalog)

    def data_version(self) -> str:
        """The resolved CRC Open release: id and index checksum."""
        self._all_series()
        if self._release is None:
            return f"crc-open:{self.catalog or 'public'}:unresolved"
        return f"crc-open:{self._release.id}:{self._release.sha256}"

    def _all_series(self) -> list[_Series]:
        if self._series is None:
            out: list[_Series] = []
            inspection = self._src().inspect()
            if inspection.releases:
                self._release = inspection.releases[0]
            for s in inspection.series:
                if (
                    s.variable is None
                    or s.period is None
                    or s.period.start is None
                    or s.period.end is None
                ):
                    continue
                out.append(
                    (
                        s.variable.id.split(":")[-1],
                        s.scenario.id if s.scenario else None,
                        Window(int(s.period.start), int(s.period.end)),
                        s.period,
                    )
                )
            self._series = out
        return self._series

    def windows(self, variable: str, scenario: str) -> list[Window]:
        return sorted(
            {
                w
                for v, sc, w, _ in self._all_series()
                if v == variable and sc in (scenario, None)
            },
            key=lambda w: (w.start, w.end),
        )

    def _period(self, variable: str, scenario: str, window: Window) -> Period:
        for v, sc, w, p in self._all_series():
            if v == variable and sc in (scenario, None) and w == window:
                return p
        raise LookupError(f"no CRC Open series {variable}/{scenario}/{window}")

    def quantiles(
        self,
        assets: Sequence[Asset],
        variable: str,
        scenario: str,
        window: Window,
        qs: Sequence[float],
    ) -> pd.DataFrame:
        lats = [a.lat for a in assets]
        lons = [a.lon for a in assets]
        area = padded_bounds(lats, lons)
        rps = [1.0 / (1.0 - q) for q in qs]
        book = Assets(
            {
                "asset_id": [a.asset_id for a in assets],
                "longitude": lons,
                "latitude": lats,
            },
            location=PointColumns(longitude="longitude", latitude="latitude"),
        )
        # Resolve the period first: it inspects the release once, so the client
        # built next is pinned to that release for this and every later read.
        period = self._period(variable, scenario, window)
        table = (
            self._src()
            .select(area=area, variables=f"crc:{variable}", scenarios=scenario)
            .select(periods=period)
            .evaluate(book, spatial=SpatialMatch.covering())
            .return_periods(rps)
            .read()
            .table
        )
        df: pd.DataFrame = table.select(
            ["asset_id", "support_id", "query_value", "value", "failure"]
        ).to_pandas()
        ok = df["failure"].isna() & df["value"].notna()
        df = df[ok].copy()
        df["q"] = 1.0 - 1.0 / df["query_value"].astype(float)
        # map back exactly onto the requested grid (float round-trip noise)
        grid = np.asarray(qs, dtype=float)
        df["q"] = grid[
            np.abs(df["q"].to_numpy()[:, None] - grid[None, :]).argmin(axis=1)
        ]
        df["asset_id"] = df["asset_id"].astype(str)
        return df[["asset_id", "support_id", "q", "value"]].reset_index(drop=True)


def padded_bounds(
    lats: Sequence[float], lons: Sequence[float], pad: float = 0.1
) -> Bounds:
    """Bounds around the points, padded by ``pad`` degrees.

    Latitude padding stops at the poles. Longitude uses the smallest arc that
    covers the points, so points either side of the antimeridian give bounds
    with west > east (crossing it), as ``Bounds`` expects; padding past
    +/-180 wraps round.
    """
    south, north = max(min(lats) - pad, -90.0), min(max(lats) + pad, 90.0)
    # Distinct longitudes only (180 and -180 are the same meridian): repeated
    # values would add zero-width gaps and make one meridian look like a circle.
    xs = sorted({-180.0 if float(x) == 180.0 else float(x) for x in lons})
    # The covering arc starts just after the widest gap between neighbours
    # (including the gap that wraps from the last point to the first).
    gaps = [(xs[(i + 1) % len(xs)] - x) % 360.0 for i, x in enumerate(xs)]
    if len(xs) == 1:
        gaps = [360.0]
    i = max(range(len(xs)), key=lambda k: gaps[k])
    west, span = xs[(i + 1) % len(xs)], 360.0 - gaps[i]
    if span + 2 * pad >= 360.0:
        return Bounds(west=-180.0, south=south, east=180.0, north=north)

    def wrap(x: float) -> float:
        return ((x + 180.0) % 360.0) - 180.0 if not -180.0 <= x <= 180.0 else x

    return Bounds(
        west=wrap(west - pad), south=south, east=wrap(west + span + pad), north=north
    )


# --------------------------------------------------------------------------- table
# pandas infers compression only from a path; the table is parsed from bytes.
_Compression = Literal["gzip", "bz2", "zip", "xz", "zstd", "tar"]
_COMPRESSION: dict[str, _Compression] = {
    ".gz": "gzip",
    ".bz2": "bz2",
    ".zip": "zip",
    ".xz": "xz",
    ".zst": "zstd",
    ".tar": "tar",
}


def _to_canonical_units(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Convert ``value`` from each row's ``units`` to its variable's canonical
    units. Raises ValueError for units that cannot be converted."""
    df = df.copy()
    df["value"] = df["value"].astype(float)
    units = df["units"].astype("string").str.strip().fillna("").astype(str)
    for variable, u in sorted(set(zip(df["variable"].astype(str), units))):
        target = info(variable).units
        if not u or not target:
            continue
        try:
            scale, offset = unit_conversion(u, target)
        except ValueError as err:
            raise ValueError(f"{path}: variable {variable!r}: {err}") from err
        rows = (df["variable"].astype(str) == variable) & (units == u)
        df.loc[rows, "value"] = df.loc[rows, "value"] * scale + offset
    return df


class TableSource:
    """Quantiles from a file with columns: variable, scenario, window_start,
    window_end, (asset_id | h3_r5), q, value[, support_id][, units].

    ``units`` states the units of ``value`` per row; values are converted to the
    variable's canonical units (e.g. cm -> mm, degF -> degC). Rows without units
    are taken to be in canonical units already, except that temperatures above
    150 are read as Kelvin.
    """

    name: str = "table"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        # Read the file once and hash those same bytes, so the version always
        # names the snapshot the rows came from, even if the file is replaced.
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        compression = _COMPRESSION.get(self.path.suffix.lower())
        if compression == "zstd" and importlib.util.find_spec("zstandard") is None:
            # pandas needs the optional zstandard package, which crc-sdk does
            # not depend on; say so rather than fail inside pandas.
            raise ValueError(
                f"{self.path}: reading a .zst table needs the 'zstandard' "
                "package (pip install zstandard), or use parquet or .csv.gz"
            )
        df = (
            pd.read_parquet(io.BytesIO(raw))
            if self.path.suffix == ".parquet"
            else read_csv_ids(raw, ["asset_id", "h3_r5", "support_id"], compression)
        )
        need = {"variable", "scenario", "window_start", "window_end", "q", "value"}
        miss = need - set(df.columns)
        if miss or not ({"asset_id", "h3_r5"} & set(df.columns)):
            raise ValueError(
                f"{self.path}: missing columns {sorted(miss) or ''} "
                "(+ one of asset_id / h3_r5)"
            )
        if "units" in df.columns:
            df = _to_canonical_units(df, self.path)
        self.df = df
        self._slices: dict[
            tuple[str, str, Window],
            tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]],
        ] = {}

    def data_version(self) -> str:
        return f"table:{self.path.name}:sha256:{self.sha256}"

    def _index(
        self, variable: str, scenario: str, window: Window
    ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
        """Rows of one variable / scenario / window, grouped once by asset id and
        by H3 cell, so each asset is a dictionary lookup."""
        key = (variable, scenario, window)
        if key not in self._slices:
            d = self.df[
                (self.df.variable == variable)
                & (self.df.scenario == scenario)
                & (self.df.window_start == window.start)
                & (self.df.window_end == window.end)
            ]
            by_asset: dict[str, pd.DataFrame] = {}
            by_cell: dict[str, pd.DataFrame] = {}
            if "asset_id" in d.columns:
                ids = d.asset_id.astype(str)
                by_asset = {str(k): g for k, g in d[ids.notna()].groupby(ids)}
            if "h3_r5" in d.columns:
                cells = d[d.h3_r5.notna()]
                by_cell = {str(k): g for k, g in cells.groupby(cells.h3_r5.astype(str))}
            self._slices[key] = (by_asset, by_cell)
        return self._slices[key]

    def windows(self, variable: str, scenario: str) -> list[Window]:
        d = self.df[(self.df.variable == variable) & (self.df.scenario == scenario)]
        return sorted(
            {Window(int(a), int(b)) for a, b in zip(d.window_start, d.window_end)},
            key=lambda w: (w.start, w.end),
        )

    def quantiles(
        self,
        assets: Sequence[Asset],
        variable: str,
        scenario: str,
        window: Window,
        qs: Sequence[float],
    ) -> pd.DataFrame:
        by_asset, by_cell = self._index(variable, scenario, window)
        rows: list[dict[str, str | float]] = []
        for a in assets:
            # The asset's own rows take precedence over its H3 cell's.
            if a.asset_id in by_asset:
                sub, sup = by_asset[a.asset_id], f"asset:{a.asset_id}"
            elif a.h3_r5 and a.h3_r5 in by_cell:
                sub, sup = by_cell[a.h3_r5], f"h3:{a.h3_r5}"
            else:
                continue
            for q, v in zip(sub.q, sub.value):
                rows.append(
                    {
                        "asset_id": a.asset_id,
                        "support_id": sup,
                        "q": float(q),
                        "value": float(v),
                    }
                )
        return pd.DataFrame(rows, columns=["asset_id", "support_id", "q", "value"])


# --------------------------------------------------------------------------- cache
class CachedSource:
    """Wrap a source with an on-disk parquet cache keyed by every query input."""

    def __init__(self, inner: HazardSource, cache_dir: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._version: str | None = None
        self._windows: dict[tuple[str, str], list[Window]] = {}

    def data_version(self) -> str:
        if self._version is None:
            self._version = self.inner.data_version()
        return self._version

    def windows(self, variable: str, scenario: str) -> list[Window]:
        key = (variable, scenario)
        if key not in self._windows:
            self._windows[key] = self.inner.windows(variable, scenario)
        return self._windows[key]

    def quantiles(
        self,
        assets: Sequence[Asset],
        variable: str,
        scenario: str,
        window: Window,
        qs: Sequence[float],
    ) -> pd.DataFrame:
        # Every input a source may consume, exactly: each asset's full record
        # (id, coordinates, H3 cell, ...) and the quantile levels unrounded.
        key = json.dumps(
            {
                "v": self.data_version(),
                "var": variable,
                "sc": scenario,
                "w": [window.start, window.end],
                "qs": [repr(float(q)) for q in qs],
                "assets": sorted(
                    json.dumps(a.model_dump(mode="json"), sort_keys=True)
                    for a in assets
                ),
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        f = self.cache_dir / f"{variable}_{window}_{digest}.parquet"
        if f.exists():
            return pd.read_parquet(f)
        df = self.inner.quantiles(assets, variable, scenario, window, qs)
        df.to_parquet(f, index=False)
        return df


def make_source(
    charter: Charter, project_dir: Path, cache: bool = True
) -> HazardSource:
    h = charter.hazard
    if h.source == "table":
        if not h.table_path:
            raise ValueError("hazard.source=table requires hazard.table_path")
        src: HazardSource = TableSource(Path(project_dir) / h.table_path)
    else:
        src = CrcOpenSource(h.catalog)
    return CachedSource(src, Path(project_dir) / "cache") if cache else src
