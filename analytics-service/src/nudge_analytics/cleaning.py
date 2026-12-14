"""Issue detection and user-controlled cleaning toggles (the per-issue include/exclude choice)."""
from __future__ import annotations

import pandas as pd

from .errors import MappingError

# (issue key, flag column, label, toggle name, default exclude?)
ISSUES = [
    ("exact_duplicates", "is_exact_duplicate", "Exact duplicate rows", "exclude_exact_duplicates", True),
    ("returns", "is_return", "Returns / cancellations", "exclude_returns", True),
    ("nonpositive_price", "is_nonpositive_price", "Zero or negative unit price", "exclude_nonpositive_price", True),
    # a missing customer ID does not invalidate a sale, so it is kept unless the user chooses otherwise
    ("missing_customer", "is_missing_customer", "Missing customer ID", "exclude_missing_customer", False),
]
DEFAULT_CLEANING = {toggle: default for _, _, _, toggle, default in ISSUES}


def merge_cleaning(current: dict | None, update: dict | None) -> dict:
    merged = {**DEFAULT_CLEANING, **(current or {})}
    for key, value in (update or {}).items():
        if key not in DEFAULT_CLEANING:
            raise MappingError(f"Unknown cleaning option: {key}.")
        if value is not None:
            merged[key] = bool(value)
    return merged


def issues_report(df: pd.DataFrame, cleaning: dict) -> list[dict]:
    rows = []
    for key, flag, label, toggle, _ in ISSUES:
        if key == "missing_customer" and "customerId" not in df.columns:
            continue
        mask = df[flag]
        count = int(mask.sum())
        rows.append({
            "key": key,
            "label": label,
            "toggle": toggle,
            "rows": count,
            "share": round(count / len(df), 4) if len(df) else 0.0,
            "revenueSum": round(float(df.loc[mask, "revenue"].sum()), 2) if "revenue" in df else None,
            "excluded": bool(cleaning.get(toggle, False)),
        })
    return rows


def apply_cleaning(df: pd.DataFrame, cleaning: dict, *, keep_returns: bool = False) -> pd.DataFrame:
    """Rows excluded according to the toggles. `keep_returns=True` is for analyses (churn) that use returns."""
    keep = pd.Series(True, index=df.index)
    for key, flag, _, toggle, _ in ISSUES:
        if key == "returns" and keep_returns:
            continue
        if cleaning.get(toggle, False):
            keep &= ~df[flag]
    return df[keep]
