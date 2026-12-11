"""Check every public source against its live publisher.

Opt in with ``CRC_SDK_LIVE=1``; the nightly ``live`` workflow sets it. Each check
discovers the current publication and reads a very small selection with an
ephemeral cache, so it sees what a new user sees today. Assertions are
invariants of the source (rows decode, values are present, terms are recorded),
never values or labels of one release.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pytest
from crc_framework import Duration, TimeUnit

from crc_sdk import (
    CHIRPS,
    CMIP6,
    ECCCIDF,
    EDO,
    ERA5,
    HYDAT,
    ISD,
    JRC,
    NEX,
    USGS,
    Bounds,
    Cache,
    Coverage,
    CRCOpen,
    ECCCDaily,
    FieldsOfTheWorld,
    GHCNh,
    IBTrACS,
    NOAASeaLevel,
    NOAAWaterLevels,
    Period,
    Runtime,
    USDACropland,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("CRC_SDK_LIVE") != "1", reason="set CRC_SDK_LIVE=1"
)

PHOENIX = Bounds(west=-112.06, south=33.40, east=-111.98, north=33.46)
YEAR = Period.window(2020, 2020)


def runtime() -> Runtime:
    return Runtime(cache=Cache.ephemeral())


# Discovery resources that the publisher serves without terms of their own: the
# CMIP6 catalogue and its dataset rows, NEX bucket listings, and NEX series
# inventories. Any other resource is data and must carry its terms.
DISCOVERY = re.compile(
    r"^https://cmip6-pds\.s3\.us-west-2\.amazonaws\.com/pangeo-cmip6\.csv(#|$)"
    r"|^https://nex-gddp-cmip6\.s3\.us-west-2\.amazonaws\.com/"
    r"(\?list-type=2&|NEX-GDDP-CMIP6/.*/$)"
)


def assert_terms(identities: Any) -> None:
    """Every resource is identified, and every data resource records its terms."""
    resources = [r for identity in identities for r in identity.resources]
    assert resources, "no source resource was recorded"
    for resource in resources:
        assert resource.uri and resource.sha256, resource
    data = [r for r in resources if not DISCOVERY.search(r.uri)]
    assert data, "no data resource was recorded"
    for resource in data:
        assert resource.license, f"no licence: {resource.uri}"
        assert resource.attribution, f"no attribution: {resource.uri}"
        assert resource.retrieved_at is not None, f"no retrieval time: {resource.uri}"


def assert_sourced(result: Any) -> None:
    """Rows arrived, some carry values, and the source terms are recorded."""
    table = result.table
    assert table.num_rows > 0, "the selection returned no rows"
    if "value" in table.column_names:
        assert table["value"].null_count < table.num_rows, "every value is missing"
    assert_terms(result.report.source_identities)


def test_crc_open() -> None:
    run = runtime()
    source = CRCOpen().select(
        variables=CRCOpen.Variable.ANNUAL_MAXIMUM_DAILY_MAXIMUM_TEMPERATURE,
        area=PHOENIX,
    )
    series = source.inspect(runtime=run).series
    assert series, "the current release lists no tx_max series"
    releases = {s.release.id for s in series if s.release is not None}
    assert len(releases) == 1, f"one inventory spans releases {releases}"
    assert_sourced(source.select(series=series[0]).read(runtime=run))


@pytest.mark.parametrize(
    ("product", "area"),
    [
        # GloFAS maps only large rivers: the Rhine at Cologne and the
        # Mississippi at St. Louis flood at long return periods in both.
        (JRC.Product.EFAS, Bounds(west=6.95, south=50.92, east=6.99, north=50.95)),
        (
            JRC.Product.GLOFAS,
            Bounds(west=-90.20, south=38.58, east=-90.14, north=38.64),
        ),
    ],
    ids=["efas", "glofas"],
)
def test_jrc(product: JRC.Product, area: Bounds) -> None:
    assert_sourced(JRC(product=product).select(area=area).read(runtime=runtime()))


def test_edo() -> None:
    source = EDO(product=EDO.Product.SOIL_MOISTURE_INDEX).select(
        area=Bounds(west=8.0, south=50.0, east=8.1, north=50.1), time=YEAR
    )
    assert_sourced(source.read(runtime=runtime()))


def test_era5() -> None:
    # Every hour is a global chunk, so even one pixel of one year reads about
    # 36 GB. Inspection opens the store, decodes its time axis and names the
    # inventory release without reading values.
    inventory = (
        ERA5(indicator=ERA5.Indicator.ANNUAL_MAXIMUM_DAILY_MAXIMUM_TEMPERATURE)
        .select(area=PHOENIX, time=YEAR)
        .inspect(runtime=runtime())
    )
    assert inventory.releases, "ERA5 names no inventory release"
    assert_terms([inventory.source])


MODEL_RUN: dict[str, Any] = {"model": "ACCESS-CM2", "scenario": "historical"}


@pytest.mark.parametrize(
    "source",
    [
        CMIP6(
            indicator=CMIP6.Indicator.ANNUAL_MAXIMUM_DAILY_PRECIPITATION, **MODEL_RUN
        ),
        NEX(indicator=NEX.Indicator.ANNUAL_MAXIMUM_DAILY_PRECIPITATION, **MODEL_RUN),
    ],
    ids=["cmip6", "nex"],
)
def test_model_runs(source: CMIP6 | NEX) -> None:
    run = runtime()
    series = source.inspect(runtime=run).series
    assert series, "no ACCESS-CM2 historical series is listed"
    recipe = source.select(
        series=series[0], area=PHOENIX, time=Period.window(2014, 2014)
    )
    assert_sourced(recipe.read(runtime=run))


# Most hourly station-years miss an hour somewhere; relax both rules.
HOURLY: dict[str, Any] = {
    "daily_coverage": Coverage.minimum_fraction(0.75),
    "coverage": Coverage.minimum_fraction(0.9),
}


@pytest.mark.parametrize(
    "source",
    [
        GHCNh(
            indicator=GHCNh.Indicator.ANNUAL_MAXIMUM_DAILY_MAXIMUM_TEMPERATURE, **HOURLY
        ),
        ISD(indicator=ISD.Indicator.ANNUAL_MAXIMUM_DAILY_MAXIMUM_TEMPERATURE, **HOURLY),
    ],
    ids=["ghcnh", "isd"],
)
def test_hourly_stations(source: GHCNh | ISD) -> None:
    run = runtime()
    stations = source.select(area=PHOENIX, time=YEAR).inspect(runtime=run).stations
    assert stations, "no station is listed at Phoenix airport"
    assert_sourced(source.select(stations=stations[0], time=YEAR).read(runtime=run))


@pytest.mark.parametrize(
    ("provider", "station"),
    [(ECCCDaily, "6158731"), (HYDAT, "02HA014")],
    ids=["eccc-daily", "hydat"],
)
def test_canadian_daily_stations(
    provider: type[ECCCDaily] | type[HYDAT], station: str
) -> None:
    recipe = provider().select(stations=station, time=YEAR)
    assert_sourced(recipe.read(runtime=runtime()))


def test_usgs() -> None:
    recipe = USGS().select(
        area=Bounds(west=-75.79, south=38.99, east=-75.78, north=39.0), time=YEAR
    )
    assert_sourced(recipe.read(runtime=runtime()))


def test_noaa_water_levels() -> None:
    source = NOAAWaterLevels().select(stations="8638610")
    run = runtime()
    assert_sourced(source.read(runtime=run))
    assert_sourced(source.levels().read(runtime=run))


def test_noaa_sea_level() -> None:
    recipe = NOAASeaLevel().select(stations="8638610")
    assert_sourced(recipe.read(runtime=runtime()))


def test_eccc_idf() -> None:
    run = runtime()
    assert ECCCIDF().inspect(runtime=run).indicators
    # Prince Edward Island is the smallest provincial archive.
    source = ECCCIDF(
        duration=Duration(1, unit=TimeUnit.HOUR),
        province=ECCCIDF.Province.PRINCE_EDWARD_ISLAND,
    )
    series = source.inspect(runtime=run).series
    assert series, "the PEI archive lists no one-hour series"
    assert_sourced(source.select(series=series[0]).read(runtime=run))


# data.chc.ucsb.edu often refuses or times out GitHub-hosted runners while it
# serves other clients, so CHIRPS is checked only outside GitHub Actions.
@pytest.mark.skipif(
    os.environ.get("GITHUB_ACTIONS") == "true",
    reason="the CHIRPS host often refuses GitHub-hosted runners",
)
def test_chirps() -> None:
    recipe = CHIRPS().select(
        area=Bounds(west=36.80, south=-1.30, east=36.82, north=-1.28),
        time=Period.window(2020, 2020),
    )
    assert_sourced(recipe.read(runtime=runtime()))


def test_ibtracs() -> None:
    recipe = IBTrACS(agency=IBTrACS.Agency.USA).select(
        area=Bounds(west=-98.0, south=18.0, east=-78.0, north=31.0),
        time=Period.window(2024, 2024),
    )
    assert_sourced(recipe.read(runtime=runtime()))


# About 1 x 1 km of cropland on the Des Moines River, Iowa.
IOWA = Bounds(west=-93.95, south=42.05, east=-93.94, north=42.06)


def test_usda_cropland() -> None:
    run = runtime()
    series = USDACropland().inspect(runtime=run).series
    years = [s.period for s in series if s.period is not None and s.period.end]
    assert years, "USDA Cropland lists no published year"
    latest = max(years, key=lambda period: period.end or 0)
    layer = USDACropland().select(area=IOWA, periods=[latest])
    assert_sourced(layer.read(runtime=run))


def test_fields_of_the_world() -> None:
    layer = FieldsOfTheWorld().select(area=IOWA)
    assert_sourced(layer.read(runtime=runtime()))
