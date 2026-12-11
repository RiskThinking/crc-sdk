import math

import numpy as np
import numpy.typing as npt
import pytest

from crc_sdk.pievc import (
    Composite,
    Operator,
    ScaleKind,
    Scoring,
    ScoringSpec,
    Window,
    indicator_probability,
)
from crc_sdk.pievc._hazard import resolve_window
from crc_sdk.pievc._variables import normalise

GT, GE, LT, LE = Operator.GT, Operator.GE, Operator.LT, Operator.LE

QS = np.array(
    [
        0.01,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.98,
        0.99,
        0.995,
        0.998,
        0.999,
    ]
)


def gumbel_q(
    q: npt.NDArray[np.float64], mu: float = 50.0, beta: float = 10.0
) -> npt.NDArray[np.float64]:
    return mu - beta * np.log(-np.log(q))


def band(s: Scoring, risk: int) -> str:
    b = s.band(risk)
    assert b is not None
    return b.label


def gumbel_sf(x: float, mu: float = 50.0, beta: float = 10.0) -> float:
    return 1 - math.exp(-math.exp(-(x - mu) / beta))


@pytest.mark.parametrize("x", [45.0, 60.0, 80.0, 100.0])
def test_exceedance_matches_gumbel_inside_support(x: float) -> None:
    r = indicator_probability(QS, gumbel_q(QS), GT, x)
    assert r.p == pytest.approx(gumbel_sf(x), rel=1e-6)
    assert "extrapolated" not in r.flags
    assert r.median == pytest.approx(gumbel_q(np.array([0.5]))[0], rel=1e-6)


def test_exceedance_extrapolated_tail_is_reasonable() -> None:
    x = 140.0  # beyond the 99.9% sample (~119)
    r = indicator_probability(QS, gumbel_q(QS), GT, x)
    assert "extrapolated" in r.flags
    assert r.p < 1e-3
    assert r.p == pytest.approx(gumbel_sf(x), rel=1e-6)  # the fitted Gumbel tail


def test_lower_tail_operator() -> None:
    v = gumbel_q(QS)
    r = indicator_probability(QS, v, LT, 45.0)
    assert r.p == pytest.approx(1 - gumbel_sf(45.0), rel=1e-6)


def test_monotone_and_complementary() -> None:
    v = gumbel_q(QS)
    ps = [indicator_probability(QS, v, GT, x).p for x in np.linspace(20, 150, 40)]
    assert all(a >= b for a, b in zip(ps, ps[1:]))
    for x in (40.0, 70.0):
        up = indicator_probability(QS, v, GT, x).p
        lo = indicator_probability(QS, v, LE, x).p
        assert up + lo == pytest.approx(1.0, abs=1e-9)


def test_count_variable_with_atom_at_zero() -> None:
    # 40% of years have zero hot days: a hurdle fit with a point mass at zero
    v = np.where(QS <= 0.4, 0.0, (QS - 0.4) * 50)
    hot = "hot_days"
    assert indicator_probability(QS, v, GT, 0, hot).p == pytest.approx(0.6, abs=1e-9)
    assert indicator_probability(QS, v, GE, 0, hot).p == pytest.approx(1.0, abs=1e-5)
    assert indicator_probability(QS, v, LE, 0, hot).p == pytest.approx(0.4, abs=1e-9)


def test_non_monotone_input_is_repaired() -> None:
    v = gumbel_q(QS)
    v[5] = v[4] - 3  # sampling noise
    p = indicator_probability(QS, v, LE, 55.0).p
    assert 0 < p < 1


def test_kelvin_conversion_and_floor() -> None:
    v, notes = normalise("tx_max", np.array([290.0, 300.0, 310.0]))
    assert v[1] == pytest.approx(26.85) and "K->degC" in notes
    v, notes = normalise("tx_max", np.array([20.0, 30.0]))
    assert v[0] == 20.0 and not notes
    v, notes = normalise("fwi", np.array([-2.0, 5.0]))
    assert v[0] == 0.0


def test_pievc_scale_bands() -> None:
    s = Scoring(ScoringSpec(family=ScaleKind.PIEVC_0_7))
    assert [
        s.likelihood(p) for p in (0.0005, 0.001, 0.011, 0.05, 0.1, 0.3, 0.5, 0.9)
    ] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert s.likelihood(float("nan")) is None
    assert band(s, 11) == "Low" and band(s, 12) == "Medium" and band(s, 37) == "High"


def test_iso_scale_and_weighted_composite() -> None:
    s = Scoring(
        ScoringSpec(
            family=ScaleKind.ISO_1_5,
            composite=Composite.WEIGHTED,
            consequence_dimensions=["safety", "service"],
            weights={"safety": 2, "service": 1},
        )
    )
    assert s.likelihood(0.3) == 4
    assert s.composite({"safety": 3, "service": 4}) == 3  # 10/3 = 3.33
    assert s.composite({"safety": 4, "service": 5}) == 4  # 13/3 = 4.33
    assert s.composite({"safety": None, "service": 5}) == 5
    assert s.composite({"safety": 2, "service": 3}) == 2  # 7/3 = 2.33
    assert s.composite({"safety": 3, "service": 2}) == 3  # 8/3 = 2.67
    assert s.composite({"safety": None, "service": None}) is None
    assert band(s, 17) == "Extreme"


def test_weighted_composite_requires_weights() -> None:
    with pytest.raises(ValueError):
        ScoringSpec(composite=Composite.WEIGHTED, weights={"safety": 1})


def test_resolve_window() -> None:
    ws = [
        Window(2021, 2030),
        Window(2046, 2055),
        Window(2041, 2050),
        Window(2086, 2095),
    ]
    assert resolve_window(ws, None)[0] == Window(2021, 2030)
    assert resolve_window(ws, 2050)[0] == Window(2046, 2055)
    w, flags = resolve_window(ws, 2100)
    assert w == Window(2086, 2095) and "beyond latest window" in flags[0]
