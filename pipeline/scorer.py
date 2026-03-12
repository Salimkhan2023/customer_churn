
from __future__ import annotations
import os, warnings
import numpy as np
import pandas as pd
from . import config as C
from .utils import ensure_dir, month_str, rev_gap_norm
from .forecaster import forecast_series
from .audit import append_scoring_audit
from .logger import get_logger

def _compute_baseline(series: pd.Series, target_month: pd.Period, window=3) -> float | None:
    if not series.index.is_unique:
        series = series.groupby(level=0).last()
    past_months = [target_month-1, target_month-2, target_month-3]
    vals=[]
    for m in past_months:
        if m in series.index:
            v = series.loc[m]
            if isinstance(v, (pd.Series, np.ndarray, list)):
                vv = pd.Series(v).dropna()
                if not vv.empty: vals.append(float(vv.iloc[-1]))
            else:
                try:
                    fv=float(v)
                    if np.isfinite(fv): vals.append(fv)
                except Exception: pass
    if len(vals) >= C.MIN_HISTORY:
        return float(np.nanmean(vals))
    return None

def _prepare_series(df: pd.DataFrame, cust: str, col: str) -> pd.Series:
    s = (df.loc[df['CUSTOMER_ID']==cust, ['YEAR_MONTH', col]]
           .dropna(subset=['YEAR_MONTH'])
           .set_index('YEAR_MONTH')[col]
           .astype(float))
    s = s.groupby(level=0).last().sort_index()
    return s

def _build_features_tminus1(panel: pd.DataFrame, score_month: pd.Period, cust: str, feats: list[str]) -> pd.Series:
    tminus1 = score_month - 1
    row = panel[(panel['CUSTOMER_ID']==cust) & (panel['YEAR_MONTH']==tminus1)]
    if row.empty:
        return pd.Series(index=feats, dtype=float)
    v = row[feats].iloc[0].copy()
    return v.astype(float)

def _safe_norm(fore_val: float | None, base_val: float | None) -> float:
    try:
        fv = float(fore_val)
        bv = float(base_val) if base_val is not None else np.nan
        if np.isfinite(fv) and np.isfinite(bv) and bv > 0:
            return fv / bv
    except Exception:
        pass
    return np.nan

def score_month(panel: pd.DataFrame,
                best_pack: dict,
                score_month: pd.Period,
                run_id: str | None = None,
                customers: list[str] | None = None,
                append: bool = True) -> str:
    ensure_dir(C.OUTPUT_DIR)
    if customers is None:
        custs = panel['CUSTOMER_ID'].unique()
    else:
        custs = np.array(customers)
    _log = get_logger(f"scorer.{run_id or 'na'}", log_dir="logs", run_id=(run_id or "na"))
    _log.info("Scoring month=%s over %d customers (append=%s)", score_month, len(custs), append)

    feature_cols = best_pack.get('feature_cols', [c for c in C.FEATURES if c in panel.columns])
    est = best_pack['estimator']

    out_path = os.path.join(C.OUTPUT_DIR, f"predictions_{month_str(score_month)}.csv")
    write_header = True
    if append and os.path.exists(out_path):
        write_header = False
    stream_buffer = []
    FLUSH_EVERY = 500
    total_rows = 0

    for cust in custs:
        # ---- series + forecasts ----
        rev_s = _prepare_series(panel, cust, 'monthly_revenue')
        shp_s = _prepare_series(panel, cust, 'monthly_shipments')
        rev_fore = float(forecast_series(rev_s, horizon=1)[0]) if len(rev_s) > 0 else 0.0
        shp_fore = float(forecast_series(shp_s, horizon=1)[0]) if len(shp_s) > 0 else 0.0
        rev_tmp = rev_s.copy(); shp_tmp = shp_s.copy()
        rev_tmp.loc[score_month] = rev_fore; shp_tmp.loc[score_month] = shp_fore

        # ---- baselines, norms, WI, rule ----
        rev_base_t = _compute_baseline(rev_tmp, score_month, window=C.BASELINE_WINDOW)
        shp_base_t = _compute_baseline(shp_tmp, score_month, window=C.BASELINE_WINDOW)
        rev_norm_t = _safe_norm(rev_fore, rev_base_t)
        shp_norm_t = _safe_norm(shp_fore, shp_base_t)
        wi_t = np.nan
        if np.isfinite(rev_norm_t) and np.isfinite(shp_norm_t):
            wi_t = 0.8 * rev_norm_t + 0.2 * shp_norm_t
        rule_flag = int(np.isfinite(wi_t) and (wi_t <= C.WI_THRESHOLD))

        # ---- ML predict (FIXED ORDER & SANITIZATION) ----
       # Build the ML feature row (t-1) for the customer, aligned to training cols
        x_tminus1 = _build_features_tminus1(panel, score_month, cust, feature_cols)

# Create single-row DataFrame with correct columns, fill missing as NaN
        x_df = pd.DataFrame([x_tminus1]).reindex(columns=feature_cols, fill_value=np.nan)

# Sanitize: turn ±∞ into NaN (SimpleImputer can handle NaN, not ±∞)
        x_df = x_df.replace([np.inf, -np.inf], np.nan)

# Default in case prediction fails for this row
        ml_prob = 0.0

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)  # quiet imputer warning on all-NA columns
                if hasattr(est, 'predict_proba'):
                    ml_prob = float(est.predict_proba(x_df)[:, 1][0])
                else:
                    val = float(est.decision_function(x_df)[0])
                    ml_prob = 1.0 / (1.0 + np.exp(-val))
        except Exception as e:
    # Do not crash the entire month for one bad row; log and continue
            _log.warning(
        "Predict failed for cust=%s ym=%s; set ml_prob=0.0. Error=%s",
        cust, score_month, str(e)
            )
        ml_prob = 0.0

        # ---- ensemble & row ----
        r_gap_norm = rev_gap_norm(rev_fore, rev_base_t)
        final_score = C.ALPHA * ml_prob + C.BETA * rule_flag + C.GAMMA * r_gap_norm
        final_pred = int(final_score >= C.FINAL_THRESHOLD)

        row = {
            "CUSTOMER_ID": cust,
            "YEAR_MONTH": score_month,
            "rev_forecast": rev_fore,
            "shp_forecast": shp_fore,
            "rev_baseline_t": None if rev_base_t is None else float(rev_base_t),
            "shp_baseline_t": None if shp_base_t is None else float(shp_base_t),
            "rev_norm_t": None if not np.isfinite(rev_norm_t) else float(rev_norm_t),
            "shp_norm_t": None if not np.isfinite(shp_norm_t) else float(shp_norm_t),
            "WI_t": None if not np.isfinite(wi_t) else float(wi_t),
            "rule_flag": int(rule_flag),
            "ml_prob_t": float(ml_prob),
            "rev_gap_norm_t": float(r_gap_norm),
            "final_score": float(final_score),
            "final_pred": int(final_pred)
        }
        stream_buffer.append(row); total_rows += 1

        if append and len(stream_buffer) >= FLUSH_EVERY:
            pd.DataFrame(stream_buffer).to_csv(out_path, index=False, mode='a', header=write_header)
            write_header = False; stream_buffer.clear()

    if append and len(stream_buffer) > 0:
        pd.DataFrame(stream_buffer).to_csv(out_path, index=False, mode='a', header=write_header)
        write_header = False; stream_buffer.clear()

    if not append:
        df = pd.DataFrame(stream_buffer); df.to_csv(out_path, index=False); total_rows = len(df)

    _log.info("Scored month=%s | wrote rows=%d to %s", score_month, total_rows, out_path)
    return out_path
