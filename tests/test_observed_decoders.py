"""Conformance of the source-native station quality and unit decoding."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest

from crc_sdk._observed_decoders import eccc_rows, ghcnh_rows, isd_rows
from crc_sdk._observed_sources import _catalogue_csv


def test_ghcnh_quality_is_source_aware_and_missing_reports_remain_visible(
    tmp_path: Path,
) -> None:
    flags = [
        ("1", "343", -2.2),
        ("5", "343", 3.4),
        ("5", "220", 50.0),
        ("1", "220", 4.1),
        ("", "999", -3.0),
        (None, "343", 2.0),
        ("s", "343", 55.0),
        ("1s", "343", 55.0),
        ("1", "999", 55.0),
        ("9", "343", 55.0),
        ("", "343", -999.9),
        # WMO world records bound air temperature; ISD's storage range does not.
        ("5", "343", 56.7),
        ("5", "343", 56.8),
        ("5", "343", 61.0),
        ("5", "343", -89.2),
        ("5", "343", -89.3),
    ]
    path = tmp_path / "station.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "STATION": "TEST0000001",
                    "DATE": f"2020-01-01T{hour:02d}:00:00",
                    "LATITUDE": 41.96,
                    "LONGITUDE": -87.93,
                    "temperature": value,
                    "temperature_Quality_Code": flag,
                    "temperature_Source_Code": source,
                }
                for hour, (flag, source, value) in enumerate(flags)
            ]
        ),
        path,
    )
    rows = list(ghcnh_rows(path, "TEST0000001", 2020))
    assert len(rows) == len(flags)
    valid = [row["value"] for row in rows if row["value"] is not None]
    assert valid == [-2.2, 3.4, 4.1, -3.0, 2.0, 56.7, -89.2]
    assert all(row["failure"] for row in rows if row["value"] is None)


def test_isd_tenths_celsius_quality_and_missing_sentinels(tmp_path: Path) -> None:
    path = tmp_path / "station.csv"
    path.write_text(
        'STATION,DATE,LATITUDE,LONGITUDE,TMP\n00701800001,2020-01-01T00:00:00,41.96,-87.93,"-0123,1"\n00701800001,2020-01-01T01:00:00,41.96,-87.93,"+0010,5"\n00701800001,2020-01-01T02:00:00,41.96,-87.93,"+9999,1"\n00701800001,2020-01-01T03:00:00,41.96,-87.93,"+0200,9"\n'
        + "".join(
            f'00701800001,2020-01-01T{hour:02d}:00:00,41.96,-87.93,"{tmp},5"\n'
            for hour, tmp in ((4, "+0567"), (5, "+0610"), (6, "-0892"), (7, "-0893"))
        )
    )
    rows = list(isd_rows(path, "00701800001", 2020))
    assert [row["value"] for row in rows] == [
        -12.3,
        1.0,
        None,
        None,
        56.7,
        None,
        -89.2,
        None,
    ]
    assert all(row["station_id"] == "00701800001" for row in rows)


def test_isd_keeps_one_report_per_timestamp(tmp_path: Path) -> None:
    path = tmp_path / "station.csv"
    header = "STATION,DATE,LATITUDE,LONGITUDE,REPORT_TYPE,TMP\n"
    reports = [
        # METAR (whole degrees) and SYNOP (tenths) at the same time: SYNOP wins.
        ("2020-01-01T00:00:00", "FM-15", "-0010,1"),
        ("2020-01-01T00:00:00", "FM-12", "-0008,1"),
        # A failed SYNOP loses to a valid special.
        ("2020-01-01T01:00:00", "FM-12", "+9999,9"),
        ("2020-01-01T01:00:00", "FM-16", "+0020,1"),
        # Unknown report types rank last.
        ("2020-01-01T02:00:00", "SAO", "+0030,1"),
        ("2020-01-01T02:00:00", "FM-16", "+0031,1"),
        # Without any valid report the timestamp stays missing.
        ("2020-01-01T03:00:00", "FM-15", "+9999,9"),
        ("2020-01-01T03:00:00", "FM-12", "+9999,9"),
        ("2020-01-01T04:00:00", "FM-15", "+0040,1"),
    ]
    path.write_text(
        header
        + "".join(
            f'00701800001,{when},41.96,-87.93,{kind},"{tmp}"\n'
            for when, kind, tmp in reports
        )
    )
    superseded: list[int] = []
    rows = list(isd_rows(path, "00701800001", 2020, superseded))
    assert [row["value"] for row in rows] == [-0.8, 2.0, 3.1, None, 4.0]
    times = [str(row["time"]) for row in rows]
    assert times == sorted(times)
    assert superseded == [4]


def test_station_catalogue_keeps_native_zero_padded_ids_and_unknown_locations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "history.csv"
    path.write_text(
        "USAF,WBAN,STATION NAME,LAT,LON,BEGIN,END\n"
        "007018,00001,Example,41.96,-87.93,19900101,20250824\n"
        "007019,00002,Missing,,,19900101,20250824\n"
    )
    rows = _catalogue_csv("isd", path)
    assert [row.id for row in rows] == ["00701800001", "00701900002"]
    assert rows[0].period is not None and rows[0].period.start == 1990
    assert rows[1].longitude is None and rows[1].latitude is None


def test_missing_native_columns_and_unrequested_station_fail_clearly(
    tmp_path: Path,
) -> None:
    path = tmp_path / "station.parquet"
    pq.write_table(pa.table({"STATION": ["TEST0000001"]}), path)
    with pytest.raises(ValueError, match="required source columns"):
        list(ghcnh_rows(path, "TEST0000001", 2020))
    csv = tmp_path / "station.csv"
    csv.write_text(
        'STATION,DATE,LATITUDE,LONGITUDE,TMP\nOTHER,2020-01-01T00:00:00,41.96,-87.93,"+0100,1"\n'
    )
    with pytest.raises(ValueError, match="unrequested station"):
        list(isd_rows(csv, "00701800001", 2020))


def test_eccc_accumulated_and_uncertain_precipitation_is_not_a_daily_amount() -> None:
    def day(number: int, **values: object) -> dict[str, object]:
        return {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [-79.4, 43.7]},
            "properties": {
                "CLIMATE_IDENTIFIER": "6158355",
                "LOCAL_DATE": f"2020-01-{number:02d} 00:00:00",
                **values,
            },
        }

    features = [
        day(1, TOTAL_PRECIPITATION=41.7, TOTAL_PRECIPITATION_FLAG="A"),
        day(2, TOTAL_RAIN=11.4, TOTAL_RAIN_FLAG="F"),
        day(3, TOTAL_SNOW=0, TOTAL_SNOW_FLAG="C"),
        day(4, TOTAL_PRECIPITATION=0, TOTAL_PRECIPITATION_FLAG="L"),
        day(5, TOTAL_PRECIPITATION=0, TOTAL_PRECIPITATION_FLAG="T"),
        day(6, TOTAL_PRECIPITATION=3.2, TOTAL_PRECIPITATION_FLAG="E"),
        day(7, MAX_TEMPERATURE=21.5, MAX_TEMPERATURE_FLAG="E"),
        day(8, MAX_TEMPERATURE=56.7, MIN_TEMPERATURE=-89.2),
        day(9, MAX_TEMPERATURE=61.0, MEAN_TEMPERATURE=-90.0),
    ]
    rows = eccc_rows({"type": "FeatureCollection", "features": features}, ["6158355"])
    values = [row["value"] for row in rows]
    assert values == [None, None, None, None, 0.0, 3.2, 21.5, -89.2, 56.7, None, None]
    assert all("WMO world records" in str(row["failure"]) for row in rows[-2:])
    rows = rows[:7]
    failures = [cast(dict[str, str], row["failure"]) for row in rows[:4]]
    assert [failure["code"] for failure in failures] == ["source_no_data"] * 4
    assert "accumulated over more than one day" in failures[0]["message"]
    assert all(row["failure"] is None for row in rows[4:])
