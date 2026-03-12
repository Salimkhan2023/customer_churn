
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from . import config as C

try:
    import statsmodels.api as sm
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATS_OK = True
except Exception:
    STATS_OK = False
    warnings.warn("statsmodels not available. Falling back to simple SES-like smoothing.")

def _ses_fallback_forecast(y: pd.Series, horizon: int, alpha: float = C.SES_SMOOTHING) -> np.ndarray:
    y = pd.Series(y).dropna().astype(float)
    if len(y) == 0:
        return np.zeros(horizon)
    s = y.iloc[0]
    for v in y.iloc[1:]:
        s = alpha*v + (1-alpha)*s
    return np.array([s]*horizon, dtype=float)

def _fit_ses(y: pd.Series, seasonal_periods: int | None = None):
    y = pd.Series(y).dropna().astype(float)
    if len(y) < 3:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if seasonal_periods and seasonal_periods >= 6 and len(y) >= seasonal_periods + 2:
                model = ExponentialSmoothing(y, seasonal='add', seasonal_periods=seasonal_periods, trend='add', initialization_method="estimated")
            else:
                model = ExponentialSmoothing(y, trend='add', initialization_method="estimated")
            return model.fit(optimized=True)
    except Exception:
        return None

def _fit_sarima(y: pd.Series, seasonal_period: int = C.SEASONAL_PERIOD):
    y = pd.Series(y).dropna().astype(float)
    min_len = max(10, seasonal_period + 2) if C.TRY_SARIMA else 8
    if len(y) < min_len:
        return None
    best_aic, best_res = np.inf, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in [0,1]:
            for d in [0,1]:
                for q in [0,1]:
                    if C.TRY_SARIMA:
                        for P in [0,1]:
                            for D in [0,1]:
                                for Q in [0,1]:
                                    try:
                                        res = sm.tsa.statespace.SARIMAX(y, order=(p,d,q), seasonal_order=(P,D,Q, seasonal_period), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                                        if res.aic < best_aic:
                                            best_aic, best_res = res.aic, res
                                    except Exception:
                                        continue
                    else:
                        try:
                            res = sm.tsa.statespace.SARIMAX(y, order=(p,d,q), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                            if res.aic < best_aic:
                                best_aic, best_res = res.aic, res
                        except Exception:
                            continue
    return best_res

def forecast_series(y: pd.Series, horizon: int) -> np.ndarray:
    if not STATS_OK:
        return _ses_fallback_forecast(y, horizon, alpha=C.SES_SMOOTHING)
    ses_fit = _fit_ses(y, seasonal_periods=C.SEASONAL_PERIOD)
    ses_fore = None; ses_aic = np.inf
    if ses_fit is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ses_fore = np.asarray(ses_fit.forecast(horizon), dtype=float)
                ses_aic = getattr(ses_fit, 'aic', np.inf)
        except Exception:
            ses_fore = None
    sarima_fit = _fit_sarima(y, seasonal_period=C.SEASONAL_PERIOD)
    sarima_fore = None; sarima_aic = np.inf
    if sarima_fit is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sarima_fore = np.asarray(sarima_fit.forecast(horizon), dtype=float)
                sarima_aic = getattr(sarima_fit, 'aic', np.inf)
        except Exception:
            sarima_fore = None
    if np.isfinite(sarima_aic) and (sarima_aic < ses_aic):
        return sarima_fore if sarima_fore is not None else _ses_fallback_forecast(y, horizon, alpha=C.SES_SMOOTHING)
    if ses_fore is not None:
        return ses_fore
    return _ses_fallback_forecast(y, horizon, alpha=C.SES_SMOOTHING)
