"""Canonical schema: maps an uploaded table onto Nudge.ai business roles and derives row-level flags.

Role keys intentionally match the frontend's `supportedBusinessFields` (date, orderId, product, category,
region, channel, units, unitPrice, revenue, cost) plus two roles the frontend does not have yet:
`customerId` (unlocks churn) and `productId`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .errors import MappingError


@dataclass(frozen=True)
class Role:
    key: str
    label: str
    kind: str  # "datetime" | "number" | "text" | "id"


ROLES = [
    Role("date", "Date", "datetime"),
    Role("orderId", "Order / invoice ID", "id"),
    Role("customerId", "Customer ID", "id"),
    Role("productId", "Product ID / SKU", "id"),
    Role("product", "Product name", "text"),
    Role("category", "Category", "text"),
    Role("region", "Region / country", "text"),
    Role("channel", "Channel", "text"),
    Role("units", "Units", "number"),
    Role("unitPrice", "Unit price", "number"),
    Role("revenue", "Revenue", "number"),
    Role("cost", "Cost", "number"),
]
ROLE_KEYS = [r.key for r in ROLES]

_ALIASES = {
    "date": {"date", "invoicedate", "orderdate", "transactiondate", "timestamp", "datetime", "purchasedate"},
    "orderId": {"orderid", "ordernumber", "invoice", "invoiceno", "invoicenumber", "transactionid", "orderno"},
    "customerId": {"customerid", "customer", "custid", "clientid", "userid", "customerno"},
    "productId": {"productid", "stockcode", "sku", "itemid", "productcode"},
    "product": {"product", "productname", "item", "itemname", "description", "title"},
    "category": {"category", "productcategory", "department", "productgroup"},
    "region": {"region", "country", "state", "market", "location"},
    "channel": {"channel", "saleschannel", "source"},
    "units": {"units", "quantity", "qty", "unitssold", "quantitysold"},
    "unitPrice": {"unitprice", "price", "priceperunit", "itemprice"},
    "revenue": {"revenue", "sales", "amount", "total", "linetotal", "lineamount", "salesamount", "netsales"},
    "cost": {"cost", "unitcost", "cogs"},
}

FLAG_COLUMNS = ["is_return", "is_nonpositive_price", "is_missing_customer", "is_exact_duplicate"]


def _norm(header: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(header).lower())


def suggest_mapping(headers: list[str]) -> dict[str, str]:
    """Heuristic column->role suggestion. A column is suggested for at most one role; the user confirms."""
    used: set[str] = set()
    mapping: dict[str, str] = {}
    for role in ROLES:
        match = next((h for h in headers if h not in used and _norm(h) in _ALIASES[role.key]), "")
        mapping[role.key] = match
        if match:
            used.add(match)
    return mapping


def validate_mapping(mapping: dict[str, str], headers: list[str]) -> dict[str, str]:
    clean = {k: v for k, v in mapping.items() if v}
    problems: list[str] = []
    unknown = [k for k in clean if k not in ROLE_KEYS]
    if unknown:
        problems.append(f"Unknown roles: {', '.join(unknown)}.")
    missing_cols = [v for v in clean.values() if v not in headers]
    if missing_cols:
        problems.append(f"Columns not found in the file: {', '.join(missing_cols)}.")
    values = list(clean.values())
    dup = sorted({v for v in values if values.count(v) > 1})
    if dup:
        problems.append(f"A column can only be used for one role: {', '.join(dup)}.")
    if "date" not in clean:
        problems.append("A date column must be mapped.")
    if "revenue" not in clean and not ("units" in clean and "unitPrice" in clean):
        problems.append("Map Revenue, or both Units and Unit price so that revenue can be derived.")
    if problems:
        raise MappingError(" ".join(problems))
    return clean


def _to_number(s: pd.Series) -> pd.Series:
    cleaned = s.astype("string").str.replace(r"[$,£€\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _clean_id(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip()
    out = out.str.replace(r"^(\d+)\.0+$", r"\1", regex=True)  # "13085.0" -> "13085"
    return out.mask(out == "")


def _negative_quantity(out: pd.DataFrame) -> pd.Series:
    if "units" in out:
        return (out["units"] < 0).fillna(False)
    if "revenue" in out:
        return (out["revenue"] < 0).fillna(False)
    return pd.Series(False, index=out.index)


def _cancel_prefix_flag(out: pd.DataFrame) -> tuple[pd.Series, bool]:
    """Order IDs starting with "C" mark cancellations in retail exports (e.g. Online Retail II) - but only
    trust that convention when it is consistent with negative quantities in this file."""
    none = pd.Series(False, index=out.index)
    if "orderId" not in out:
        return none, False
    pref = out["orderId"].str.upper().str.startswith("C").fillna(False).astype(bool)
    if pref.sum() < 5:
        return none, False
    share = float((pref & _negative_quantity(out)).sum() / pref.sum())
    return (pref, True) if share >= 0.9 else (none, False)


def build_canonical(raw: pd.DataFrame, mapping: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Return (canonical frame with flags, report). Never mutates `raw`."""
    mapping = validate_mapping(mapping, list(raw.columns))
    out = pd.DataFrame(index=raw.index)
    kinds = {r.key: r.kind for r in ROLES}
    for key, col in mapping.items():
        s = raw[col]
        kind = kinds[key]
        if kind == "datetime":
            out[key] = pd.to_datetime(s, errors="coerce", format="mixed")
        elif kind == "number":
            out[key] = _to_number(s)
        elif kind == "id":
            out[key] = _clean_id(s)
        else:
            out[key] = s.astype("string").str.strip()

    report: dict = {"rows_in": int(len(raw))}
    derived = False
    if "units" in out and "unitPrice" in out:
        product = out["units"] * out["unitPrice"]
        if "revenue" not in out:
            out["revenue"] = product
            derived = True
        else:
            fill = out["revenue"].isna() & product.notna()
            if fill.any():
                out.loc[fill, "revenue"] = product[fill]
                derived = True
    report["revenue_derived"] = derived

    bad_date = out["date"].isna()
    report["invalid_dates"] = int(bad_date.sum())
    out = out.loc[~bad_date].copy()
    out["_row"] = out.index + 2  # spreadsheet-style row number (header = row 1)
    out = out.reset_index(drop=True)

    # ---- row-level flags (rows are flagged, never silently dropped) ----
    prefix_flag, prefix_used = _cancel_prefix_flag(out)
    report["cancel_prefix_used"] = prefix_used
    neg = _negative_quantity(out)
    if "unitPrice" in out:
        neg = neg & (out["unitPrice"] > 0).fillna(False)  # negative qty at price 0 = stock adjustment, not a return
    out["is_return"] = (neg | prefix_flag).astype(bool)
    if "unitPrice" in out:
        out["is_nonpositive_price"] = (out["unitPrice"] <= 0).fillna(False).astype(bool)
    else:
        out["is_nonpositive_price"] = False
    out["is_missing_customer"] = out["customerId"].isna().astype(bool) if "customerId" in out else False
    dup_cols = [c for c in ROLE_KEYS if c in out.columns]
    out["is_exact_duplicate"] = out.duplicated(subset=dup_cols, keep="first")

    report["rows_out"] = int(len(out))
    report["roles_present"] = [c for c in ROLE_KEYS if c in out.columns]
    return out, report
