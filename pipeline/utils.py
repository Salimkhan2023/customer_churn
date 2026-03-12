
from __future__ import annotations
import os
import numpy as np
import pandas as pd

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def to_period(s: pd.Series) -> pd.Series:
    if not isinstance(s.dtype, pd.PeriodDtype):
        return pd.PeriodIndex(s.astype(str), freq="M")
    return s

def rev_gap_norm(fore_rev: float, base_rev: float) -> float:
    if base_rev is None or base_rev <= 0 or fore_rev is None:
        return 0.0
    gap = max(0.0, base_rev - fore_rev) / base_rev
    return float(gap)

def month_str(p: pd.Period) -> str:
    return str(p)
