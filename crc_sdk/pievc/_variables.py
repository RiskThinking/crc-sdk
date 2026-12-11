"""Hazard-source variable registry: canonical units, unit conversion, physical bounds.

CRC Open serves no unit metadata (variable.units is None in crc-sdk 1.0) and returns
temperatures in Kelvin. Every value is normalised here so indicator thresholds can be
written in the units engineers use (degC, mm, m/s, days).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VariableInfo:
    units: str  # canonical units after conversion
    kind: str  # annual_max | annual_min | annual_count | annual_total | index
    lower_bound: float | None = None  # physical floor (fitted tails can go below it)
    kelvin: bool = False  # source may deliver Kelvin -> convert to degC


REGISTRY: dict[str, VariableInfo] = {
    "rx1day": VariableInfo("mm", "annual_max", 0.0),
    "rx5day": VariableInfo("mm", "annual_max", 0.0),
    "prcptot": VariableInfo("mm", "annual_total", 0.0),
    "tx_max": VariableInfo("degC", "annual_max", kelvin=True),
    "tg_max": VariableInfo("degC", "annual_max", kelvin=True),
    "tn_max": VariableInfo("degC", "annual_max", kelvin=True),
    "tn_min": VariableInfo("degC", "annual_min", kelvin=True),
    "tx_min": VariableInfo("degC", "annual_min", kelvin=True),
    "tg_min": VariableInfo("degC", "annual_min", kelvin=True),
    "heat_index": VariableInfo("degC", "annual_max", kelvin=True),
    "humidex": VariableInfo("degC", "annual_max", kelvin=True),
    "wbgt": VariableInfo("degC", "annual_max", kelvin=True),
    "wind_max_daily_max": VariableInfo("m/s", "annual_max", 0.0),
    "wind_max_daily_mean": VariableInfo("m/s", "annual_max", 0.0),
    "fwi": VariableInfo("index", "annual_max", 0.0),
    "ffmc": VariableInfo("index", "annual_max", 0.0),
    "isi": VariableInfo("index", "annual_max", 0.0),
    "bui": VariableInfo("index", "annual_max", 0.0),
    "rflood": VariableInfo("m", "annual_max", 0.0),
    "cflood": VariableInfo("m", "annual_max", 0.0),
    "inundation": VariableInfo("m", "annual_max", 0.0),
}
for _count in (
    "hot_days",
    "summer_days",
    "tropical_nights",
    "frost_days",
    "ice_days",
    "daily_freezethaw_cycles",
    "dry_days",
    "wet_days",
    "calm_days",
    "cold_spell_days",
    "heat_wave_total_length",
    "heat_wave_max_length",
    "hot_spell_max_length",
    "max_consecutive_dry_days",
    "maximum_consecutive_wet_days",
    "maximum_consecutive_frost_days",
):
    REGISTRY[_count] = VariableInfo("days", "annual_count", 0.0)


# --------------------------------------------------------------------------- units
# Each unit: (dimension, scale, offset) so that base = value * scale + offset.
_UNITS: dict[str, tuple[str, float, float]] = {
    "mm": ("length", 0.001, 0.0),
    "cm": ("length", 0.01, 0.0),
    "m": ("length", 1.0, 0.0),
    "km": ("length", 1000.0, 0.0),
    "in": ("length", 0.0254, 0.0),
    "ft": ("length", 0.3048, 0.0),
    "m/s": ("speed", 1.0, 0.0),
    "km/h": ("speed", 1 / 3.6, 0.0),
    "mph": ("speed", 0.44704, 0.0),
    "kn": ("speed", 0.514444, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "degC": ("temperature", 1.0, 273.15),
    "degF": ("temperature", 5 / 9, 273.15 - 32 * 5 / 9),
    "days": ("time_count", 1.0, 0.0),
    "index": ("index", 1.0, 0.0),
}
_ALIASES = {
    "millimetre": "mm",
    "millimeter": "mm",
    "millimetres": "mm",
    "millimeters": "mm",
    "centimetre": "cm",
    "centimeter": "cm",
    "metre": "m",
    "meter": "m",
    "metres": "m",
    "meters": "m",
    "inch": "in",
    "inches": "in",
    "feet": "ft",
    "m s-1": "m/s",
    "m s**-1": "m/s",
    "ms-1": "m/s",
    "kph": "km/h",
    "km/hr": "km/h",
    "kmh": "km/h",
    "knot": "kn",
    "knots": "kn",
    "kt": "kn",
    "kelvin": "K",
    "k": "K",
    "degc": "degC",
    "deg c": "degC",
    "°c": "degC",
    "c": "degC",
    "celsius": "degC",
    "degf": "degF",
    "deg f": "degF",
    "°f": "degF",
    "f": "degF",
    "fahrenheit": "degF",
    "day": "days",
    "d": "days",
}


def canonical_unit(units: str) -> str | None:
    """The registry spelling of ``units``, or None if it is not a known unit."""
    u = units.strip()
    if u in _UNITS:
        return u
    return _ALIASES.get(u.lower(), u.lower() if u.lower() in _UNITS else None)


def unit_conversion(from_units: str, to_units: str) -> tuple[float, float]:
    """(scale, offset) with ``to = from * scale + offset``.

    Raises ValueError if either unit is unknown or they measure different things.
    """
    a, b = canonical_unit(from_units), canonical_unit(to_units)
    if a is None or b is None:
        unknown = from_units if a is None else to_units
        raise ValueError(f"unknown unit {unknown!r}; use one of {sorted(_UNITS)}")
    if a == b:
        return 1.0, 0.0
    (da, sa, oa), (db, sb, ob) = _UNITS[a], _UNITS[b]
    if da != db:
        raise ValueError(f"cannot convert {from_units!r} ({da}) to {to_units!r} ({db})")
    return sa / sb, (oa - ob) / sb


def canonical_threshold(variable: str, threshold: float, units: str) -> float:
    """``threshold`` in the variable's canonical units.

    Variables outside the registry are used as given. Raises ValueError if the
    units cannot be converted.
    """
    vi = info(variable)
    if not vi.units or units == vi.units:
        return threshold
    scale, offset = unit_conversion(units, vi.units)
    return threshold * scale + offset


def info(variable: str) -> VariableInfo:
    return REGISTRY.get(variable, VariableInfo("", "unknown"))


def normalise(variable: str, values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Convert raw source values to canonical units and clip to the physical floor.

    Returns (values, notes). Kelvin is detected per curve (median > 150 => Kelvin), so a
    source that already serves degC passes through untouched.
    """
    v = np.asarray(values, dtype=float).copy()
    notes: list[str] = []
    vi = info(variable)
    finite = v[np.isfinite(v)]
    if vi.kelvin and finite.size and np.median(finite) > 150.0:
        v = v - 273.15
        notes.append("K->degC")
    if vi.lower_bound is not None and finite.size and np.nanmin(v) < vi.lower_bound:
        v = np.where(np.isfinite(v), np.maximum(v, vi.lower_bound), v)
        notes.append(f"clipped<{vi.lower_bound:g}")
    return v, notes
