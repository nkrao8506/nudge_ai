"""Applicability engine: which analyses can this dataset support, and why / why not."""
from __future__ import annotations

import pandas as pd

from .cleaning import apply_cleaning
from .tasks import anomaly, churn, forecast


def _entry(task, label, description, requires, status, reasons, missing=None, defaults=None):
    return {"task": task, "label": label, "description": description, "requires": requires, "status": status,
            "reasons": reasons, "missingRoles": missing or [], "defaults": defaults or {}}


def _churn(df, cleaning):
    requires = ["date", "customerId", "revenue (or units x unit price)"]
    desc = "Rank customers by risk of going silent in the next window."
    if "customerId" not in df.columns:
        return _entry("churn", "Customer churn", desc, requires, "unavailable",
                      ["Map a Customer ID column to enable churn prediction."], ["customerId"])
    inv, ret = churn.purchase_tables(df, cleaning)
    if inv.empty:
        return _entry("churn", "Customer churn", desc, requires, "unavailable",
                      ["No purchase lines with a customer ID remain after cleaning."])
    n, n_rule = churn.infer_window(inv)
    l = 2 * n
    snaps = churn.snapshot_dates(inv["date"].min(), inv["date"].max(), n, l)
    n_cust = int(inv["customerId"].nunique())
    repeat = int((inv.groupby("customerId").size() >= 2).sum())
    reasons = [f"{n_cust} customers with purchases, {repeat} with repeat purchases.",
               f"Suggested churn window {n} days ({n_rule}); recency rule {l} days; {len(snaps)} monthly snapshots possible."]
    defaults = {"windowDays": n, "recencyDays": l}
    if n_cust < 200 or repeat < 50 or len(snaps) < churn.MIN_SNAPSHOTS:
        why = []
        if n_cust < 200:
            why.append("fewer than 200 customers")
        if repeat < 50:
            why.append("fewer than 50 repeat customers")
        if len(snaps) < churn.MIN_SNAPSHOTS:
            why.append(f"history supports only {len(snaps)} monthly snapshots (need {churn.MIN_SNAPSHOTS})")
        return _entry("churn", "Customer churn", desc, requires, "unavailable",
                      reasons + ["Not enough data: " + ", ".join(why) + "."], defaults=defaults)
    if n_cust < 500 or len(snaps) < 8:
        return _entry("churn", "Customer churn", desc, requires, "caveats",
                      reasons + ["Small sample or short history: validation will be noisy."], defaults=defaults)
    return _entry("churn", "Customer churn", desc, requires, "available", reasons, defaults=defaults)


def _forecast(df, cleaning):
    requires = ["date", "revenue or units"]
    desc = "Forecast daily demand (revenue, units or orders) with a validated method."
    sales = apply_cleaning(df, cleaning)
    y = forecast.daily_series(sales, "revenue") if len(sales) else pd.Series(dtype=float)
    metrics = ["revenue"] + (["units"] if "units" in df.columns else []) + ["orders"]
    reasons = [f"{len(y)} daily observations; metrics available: {', '.join(metrics)}."]
    defaults = {"metric": "revenue", "horizon": 14}
    if len(y) < forecast.MIN_OBSERVATIONS:
        return _entry("forecast", "Demand forecasting", desc, requires, "unavailable",
                      reasons + [f"At least {forecast.MIN_OBSERVATIONS} daily observations are needed."], defaults=defaults)
    if len(y) < 90:
        return _entry("forecast", "Demand forecasting", desc, requires, "caveats",
                      reasons + ["Under 90 days of history: only short-term weekly patterns can be learned."], defaults=defaults)
    note = [] if len(y) >= 730 else ["Under two years of history: yearly seasonality is not modelled."]
    return _entry("forecast", "Demand forecasting", desc, requires, "available", reasons + note, defaults=defaults)


def _anomaly(df, cleaning):
    requires = ["date", "revenue or units"]
    desc = "Flag unusual days and unusual transactions for human review."
    sales = apply_cleaning(df, cleaning)
    y = forecast.daily_series(sales, "revenue") if len(sales) else pd.Series(dtype=float)
    reasons = [f"{len(y)} daily observations, {len(sales)} transactions."]
    if len(y) < anomaly.MIN_DAILY_OBS:
        return _entry("anomaly", "Anomaly detection", desc, requires, "unavailable",
                      reasons + [f"At least {anomaly.MIN_DAILY_OBS} daily observations are needed."])
    if len(y) < 28 or len(sales) < anomaly.MIN_TRANSACTIONS:
        return _entry("anomaly", "Anomaly detection", desc, requires, "caveats",
                      reasons + ["Short history or few transactions: the notion of 'normal' is weakly estimated."])
    return _entry("anomaly", "Anomaly detection", desc, requires, "available",
                  reasons + ["Unsupervised: results are candidates for review, not verified errors."])


def evaluate_capabilities(df: pd.DataFrame, cleaning: dict) -> list[dict]:
    return [_churn(df, cleaning), _forecast(df, cleaning), _anomaly(df, cleaning)]
