"""Typed accessors for scalar cells read back from pandas frames in tests."""

from __future__ import annotations

import numpy as np


def num(value: object) -> float:
    """A numeric cell as float (fails the test on text, NA or missing values)."""
    assert isinstance(value, (int, float, np.integer, np.floating)), value
    return float(value)


def text(value: object) -> str:
    """A text cell as str."""
    assert isinstance(value, str), value
    return value
