
from __future__ import annotations
import pandas as pd
from . import config as C
from .utils import to_period

def load_panel() -> pd.DataFrame:
    df = pd.read_csv(C.PANEL_PATH)
    if 'YEAR_MONTH' not in df.columns:
        raise RuntimeError("YEAR_MONTH missing in panel.")
    df['YEAR_MONTH'] = to_period(df['YEAR_MONTH'])
    if 'churn' not in df.columns:
        if 'WI' not in df.columns:
            raise RuntimeError("Neither 'churn' nor 'WI' present. Build WI first.")
        df['churn'] = (df['WI'] <= C.WI_THRESHOLD).astype('Int64')
    if 'churn_next' not in df.columns:
        df = df.sort_values(['CUSTOMER_ID','YEAR_MONTH']).reset_index(drop=True)
        df['churn_next'] = df.groupby('CUSTOMER_ID')['churn'].shift(-1)
    return df
