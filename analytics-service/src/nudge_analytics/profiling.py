from __future__ import annotations

import pandas as pd


def profile_dataset(df: pd.DataFrame, report: dict) -> dict:
    span = int((df["date"].max() - df["date"].min()).days + 1) if len(df) else 0
    return {
        "rows": int(len(df)),
        "rowsRead": report["rows_in"],
        "invalidDates": report["invalid_dates"],
        "rolesPresent": report["roles_present"],
        "revenueDerived": report["revenue_derived"],
        "cancelPrefixUsed": report["cancel_prefix_used"],
        "dateRange": {"min": df["date"].min().strftime("%Y-%m-%d") if len(df) else None,
                      "max": df["date"].max().strftime("%Y-%m-%d") if len(df) else None, "spanDays": span},
        "customers": int(df["customerId"].nunique()) if "customerId" in df else None,
        "orders": int(df["orderId"].nunique()) if "orderId" in df else None,
        "products": int(df["productId" if "productId" in df else "product"].nunique())
        if ("productId" in df or "product" in df) else None,
    }
