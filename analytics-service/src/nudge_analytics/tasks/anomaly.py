"""Anomaly detection template: unsupervised, so results are items for review - not proof of error or fraud."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ..errors import InsufficientDataError
from .forecast import METRICS, daily_series

MIN_DAILY_OBS = 14
MIN_TRANSACTIONS = 200


def _robust_scale(resid: np.ndarray) -> float:
    med = np.median(resid)
    mad = np.median(np.abs(resid - med))
    if mad > 0:
        return 1.4826 * mad
    mean_abs = np.mean(np.abs(resid - med))  # zero-inflated series: MAD can be 0
    return 1.2533 * mean_abs


def detect_daily(y: pd.Series, z_threshold: float = 3.5) -> list[dict]:
    """Residual from the same-weekday median, scaled robustly (median / MAD)."""
    expected = y.groupby(y.index.dayofweek).transform("median")
    resid = (y - expected).values
    scale = _robust_scale(resid)
    if scale <= 0:
        return []
    score = (resid - np.median(resid)) / scale
    out = []
    for d, v, e, s in zip(y.index, y.values, expected.values, score):
        if abs(s) >= z_threshold:
            out.append({"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2), "expected": round(float(e), 2),
                        "score": round(float(s), 2), "direction": "high" if s > 0 else "low"})
    return sorted(out, key=lambda r: -abs(r["score"]))


def _transaction_features(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    X["log_revenue"] = np.log1p(d["revenue"].abs())
    if "units" in d.columns:
        X["log_units"] = np.log1p(d["units"].abs())
    key = "productId" if "productId" in d.columns else ("product" if "product" in d.columns else None)
    if key and "unitPrice" in d.columns:
        med = d.groupby(key)["unitPrice"].transform("median")
        ratio = (d["unitPrice"] / med).where(med > 0)
        X["log_price_ratio"] = np.log(ratio.where(ratio > 0)).fillna(0.0)
    return X


def detect_transactions(df: pd.DataFrame, top_n: int = 20, contamination: float = 0.005) -> dict:
    d = df[df["revenue"].notna()]
    if len(d) < MIN_TRANSACTIONS:
        return {"insufficient": True, "message": f"At least {MIN_TRANSACTIONS} transactions are needed.", "flagged": []}
    X = _transaction_features(d)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=0)
    iso.fit(X)
    score = -iso.score_samples(X)
    is_out = iso.predict(X) == -1
    # per-feature robust z to say *why* a row looks unusual
    z = (X - X.median()) / X.apply(lambda c: max(_robust_scale(c.values), 1e-9))
    order = np.argsort(-score)
    flagged = []
    for pos in order:
        if not is_out[pos]:
            continue
        row = d.iloc[pos]
        reasons = [f"{col.replace('log_', '').replace('_', ' ')} is unusually {'high' if z.iloc[pos][col] > 0 else 'low'}"
                   for col in X.columns if abs(z.iloc[pos][col]) > 3]
        flagged.append({
            "row": int(row["_row"]),
            "orderId": None if "orderId" not in d.columns or pd.isna(row["orderId"]) else str(row["orderId"]),
            "date": row["date"].strftime("%Y-%m-%d"),
            "product": None if "product" not in d.columns or pd.isna(row["product"]) else str(row["product"]),
            "units": None if "units" not in d.columns else float(row["units"]),
            "unitPrice": None if "unitPrice" not in d.columns else float(row["unitPrice"]),
            "revenue": round(float(row["revenue"]), 2),
            "score": round(float(score[pos]), 3),
            "reasons": reasons or ["unusual combination of value, quantity and price"],
        })
        if len(flagged) >= top_n:
            break
    return {"insufficient": False, "flaggedCount": int(is_out.sum()), "scored": int(len(d)),
            "flaggedRate": round(float(is_out.mean()), 4), "flagged": flagged}


def run_anomaly(df: pd.DataFrame, metric: str = "revenue", z_threshold: float = 3.5,
                top_n: int = 20, contamination: float = 0.005) -> dict:
    if metric not in METRICS:
        raise InsufficientDataError(f"Unknown metric '{metric}'.")
    y = daily_series(df, metric)
    daily = {"insufficient": len(y) < MIN_DAILY_OBS, "observations": int(len(y)), "anomalies": []}
    if not daily["insufficient"]:
        daily["anomalies"] = detect_daily(y, z_threshold)
        daily["method"] = (f"Daily {metric} compared with the median of the same weekday; flagged when the "
                           f"robust z-score (median/MAD) is at least {z_threshold}.")
    else:
        daily["message"] = f"At least {MIN_DAILY_OBS} daily observations are needed; found {len(y)}."
    tx = detect_transactions(df, top_n=top_n, contamination=contamination)
    return {
        "metric": metric,
        "daily": daily,
        "transactions": {**tx, "method": "Isolation Forest on value, quantity and price relative to the product's typical price."},
        "evaluation": {
            "labelled": False,
            "note": "No ground-truth labels exist, so accuracy cannot be measured. Flags are candidates for human review.",
        },
        "limitations": [
            "An anomaly is an unusual pattern, not proof of fraud or error.",
            "Retrospective detection: normal behaviour is estimated from the whole uploaded history.",
            "Legitimate events (promotions, bulk orders, holidays) are flagged just like errors.",
        ],
    }
