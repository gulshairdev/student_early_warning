"""Small shared helpers."""
import math
from typing import Any

import numpy as np
import pandas as pd


def to_python_scalar(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain Python; NaN/NA/NaT become None.

    sqlite3 cannot bind numpy integer/bool types and JSON cannot encode NaN, so
    every value leaving a DataFrame for the DB or an API response goes through here.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
