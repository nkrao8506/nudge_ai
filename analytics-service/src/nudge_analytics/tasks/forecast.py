"""Demand forecasting template.

Fixed by the template: daily aggregation, rolling-origin backtest, comparison against simple baselines,
empirical prediction intervals. Chosen from the data: the method (by backtest WAPE).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..errors import InsufficientDataError

METRICS = ("units", "revenue", "orders")
MIN_OBSERVATIONS = 28
PERIOD = 7
LAGS = (1, 2, 3, 7, 14, 28)
HGB_MIN_GAIN = 0.05  # the complex model must beat the best simple one by 5% (relative WAPE) to be chosen


def daily_series(df: pd.DataFrame, metric: str, segment_type: str = "all", segment_id: str | None = None) -> pd.Series:
    if metric not in METRICS:
        raise InsufficientDataError(f"Unknown metric '{metric}'. Use one of: {', '.join(METRICS)}.")
    d = df
    if segment_type != "all":
        if segment_type == "category":
            col = "category"
        elif segment_type == "product":
            col = "productId" if "productId" in d.columns else "product"
        else:
            raise InsufficientDataError("segmentType must be 'all', 'category' or 'product'.")
        if col not in d.columns:
            raise InsufficientDataError(f"The dataset has no column mapped for {segment_type}.")
        d = d[d[col] == segment_id]
    if d.empty:
        return pd.Series(dtype="float64")
    day = d["date"].dt.normalize()
    if metric == "units":
        if "units" not in d.columns:
            raise InsufficientDataError("Map a Units column to forecast units.")
        s = d.groupby(day)["units"].sum()
    elif metric == "revenue":
        s = d.groupby(day)["revenue"].sum()
    else:
        s = d.groupby(day)["orderId"].nunique() if "orderId" in d.columns else d.groupby(day).size()
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    # days without recorded sales count as zero demand
    return s.reindex(full, fill_value=0.0).astype("float64")


# ---- candidate methods: each takes the history array and a horizon, returns h predictions ----
def fc_moving_average(y: np.ndarray, h: int, window: int = 7) -> np.ndarray:
    return np.full(h, float(np.mean(y[-window:])))


def fc_seasonal_mean(y: np.ndarray, h: int, period: int = PERIOD, k: int = 4) -> np.ndarray:
    n = len(y)
    out = []
    for t in range(n, n + h):
        j0 = (t - n) // period + 1
        vals = [y[t - period * j] for j in range(j0, j0 + k) if t - period * j >= 0]
        out.append(float(np.mean(vals)) if vals else float(np.mean(y[-period:])))
    return np.array(out)


def _features(history: list[float], dow: int) -> list[float]:
    arr = np.asarray(history)
    row = [arr[-lag] for lag in LAGS]
    row.append(float(arr[-7:].mean()))
    row.append(float(arr[-28:].mean()))
    row.append(dow)
    return row


def fc_hgb(y: np.ndarray, h: int, start_dow: int) -> np.ndarray:
    """Gradient boosting on lag features in log space, forecast recursively."""
    ly = np.log1p(np.clip(y, 0, None))
    max_lag = max(LAGS)
    if len(ly) <= max_lag + 14:
        raise InsufficientDataError("Not enough history for the gradient-boosting forecaster.")
    X, t_ = [], []
    for t in range(max_lag, len(ly)):
        X.append(_features(list(ly[:t]), (start_dow + t) % 7))
        t_.append(ly[t])
    model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0)
    model.fit(np.array(X), np.array(t_))
    hist = list(ly)
    preds = []
    for i in range(h):
        p = float(model.predict(np.array([_features(hist, (start_dow + len(hist)) % 7)]))[0])
        p = max(p, 0.0)
        hist.append(p)
        preds.append(p)
    return np.clip(np.expm1(np.array(preds)), 0, None)


def _run(name: str, y: np.ndarray, h: int, start_dow: int) -> np.ndarray:
    if name == "moving_average_7":
        return fc_moving_average(y, h)
    if name == "seasonal_mean_4w":
        return fc_seasonal_mean(y, h)
    return fc_hgb(y, h, start_dow)


def backtest(y: pd.Series, h: int, names: list[str], n_origins: int = 4) -> dict[str, dict]:
    vals = y.values
    n = len(vals)
    origins = [n - h - i * h for i in range(n_origins)]
    origins = [o for o in origins if o >= MIN_OBSERVATIONS]
    results: dict[str, dict] = {}
    for name in names:
        actual, pred = [], []
        for o in origins:
            try:
                p = _run(name, vals[:o], h, int(y.index[0].dayofweek))
            except InsufficientDataError:
                continue
            actual.extend(vals[o:o + h])
            pred.extend(p)
        if actual:
            a, p = np.array(actual), np.array(pred)
            results[name] = {
                "wape": float(np.abs(a - p).sum() / max(np.abs(a).sum(), 1e-9)),
                "mae": float(np.abs(a - p).mean()),
                "residuals": a - p,
                "origins": len(origins),
            }
    return results


METHOD_TEXT = {
    "moving_average_7": ("7-day moving average baseline",
                         "Every future day repeats the average of the last 7 observed days."),
    "seasonal_mean_4w": ("Weekly seasonal average",
                         "Each future day repeats the average of the same weekday over the last 4 weeks."),
    "gradient_boosting_lags": ("Gradient boosting on lagged demand",
                               "A tree model on recent lags, rolling means and weekday, forecast recursively."),
}
NAME_MAP = {"moving_average_7": "moving_average_7", "seasonal_mean_4w": "seasonal_mean_4w",
            "gradient_boosting_lags": "gradient_boosting_lags"}


def run_forecast(df: pd.DataFrame, metric: str = "revenue", horizon: int = 14,
                 segment_type: str = "all", segment_id: str | None = None) -> dict:
    horizon = int(horizon)
    if not 1 <= horizon <= 90:
        raise InsufficientDataError("horizon must be between 1 and 90 days.")
    y = daily_series(df, metric, segment_type, segment_id)
    base = {"metric": metric, "segmentType": segment_type, "segmentId": segment_id or "all", "horizon": horizon}
    actual_rows = [{"date": d.strftime("%Y-%m-%d"), "label": d.strftime("%Y-%m-%d"), "actual": round(float(v), 2),
                    "forecast": None, "lower": None, "upper": None, "kind": "actual"}
                   for d, v in y.iloc[-30:].items()]
    if len(y) < MIN_OBSERVATIONS:
        return {**base, "rows": actual_rows, "historicalCount": int(len(y)),
                "lastActualDate": y.index[-1].strftime("%Y-%m-%d") if len(y) else None,
                "insufficient": True,
                "message": f"At least {MIN_OBSERVATIONS} daily observations are needed; found {len(y)}."}

    candidates = ["moving_average_7", "seasonal_mean_4w", "gradient_boosting_lags"]
    bt = backtest(y, horizon, candidates)
    if not bt:
        raise InsufficientDataError("The history is too short to validate any forecasting method at this horizon.")
    simple = {k: v for k, v in bt.items() if k != "gradient_boosting_lags"}
    best_simple = min(simple, key=lambda k: simple[k]["wape"])
    chosen = best_simple
    if "gradient_boosting_lags" in bt:
        gain = (bt[best_simple]["wape"] - bt["gradient_boosting_lags"]["wape"]) / max(bt[best_simple]["wape"], 1e-9)
        if gain > HGB_MIN_GAIN:
            chosen = "gradient_boosting_lags"

    vals = y.values
    point = _run(chosen, vals, horizon, int(y.index[0].dayofweek))
    resid = bt[chosen]["residuals"]
    if len(resid) >= 20:
        lo, hi = np.quantile(resid, [0.025, 0.975])
        interval_method = "empirical 95% quantiles of rolling-origin backtest errors"
    else:
        sd = float(np.std(vals[-28:]))
        lo, hi = -1.96 * sd, 1.96 * sd
        interval_method = "fallback: 1.96 x standard deviation of the last 28 observations (too little backtest history)"

    last = y.index[-1]
    future_rows = []
    for i, p in enumerate(point, start=1):
        d = last + pd.Timedelta(days=i)
        future_rows.append({"date": d.strftime("%Y-%m-%d"), "label": d.strftime("%Y-%m-%d"), "actual": None,
                            "forecast": round(float(p), 2), "lower": round(float(max(0.0, p + lo)), 2),
                            "upper": round(float(p + hi), 2), "kind": "forecast"})
    title, desc = METHOD_TEXT[chosen]
    return {
        **base,
        "rows": actual_rows + future_rows,
        "historicalCount": int(len(y)),
        "lastActualDate": last.strftime("%Y-%m-%d"),
        "baseline": round(float(np.mean(vals[-7:])), 2),
        "interval": round(float((hi - lo) / 2), 2),
        "method": {"name": title, "description": desc,
                   "limitations": [
                       "Forecasts extend recent patterns; they do not model promotions, pricing, stock or external events.",
                       "Yearly seasonality is not modelled unless the history covers at least two full years.",
                       "Days with no recorded sales are treated as zero demand."]},
        "selection": {
            "chosen": chosen,
            "rule": "lowest backtest WAPE; gradient boosting is used only if it beats the best simple method by more than 5%",
            "origins": int(bt[chosen]["origins"]),
            "candidates": [{"name": k, "wape": round(v["wape"], 4), "mae": round(v["mae"], 2)} for k, v in bt.items()],
            "intervalMethod": interval_method,
        },
        "insufficient": False,
    }
