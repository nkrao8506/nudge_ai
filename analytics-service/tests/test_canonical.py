import pandas as pd
import pytest

from nudge_analytics.canonical import build_canonical, suggest_mapping, validate_mapping
from nudge_analytics.errors import MappingError


def test_suggest_mapping_online_retail_headers(retail):
    m = suggest_mapping(list(retail[0].columns))
    assert m["orderId"] == "Invoice" and m["productId"] == "StockCode" and m["product"] == "Description"
    assert m["units"] == "Quantity" and m["date"] == "InvoiceDate" and m["unitPrice"] == "Price"
    assert m["customerId"] == "Customer ID" and m["region"] == "Country"
    assert m["revenue"] == ""                                    # no revenue column: it will be derived


def test_each_column_used_once():
    m = suggest_mapping(["Date", "Amount", "Total", "Qty"])
    used = [v for v in m.values() if v]
    assert len(used) == len(set(used))


def test_validation_errors():
    headers = ["a", "b"]
    with pytest.raises(MappingError, match="date"):
        validate_mapping({"revenue": "a"}, headers)
    with pytest.raises(MappingError, match="Revenue"):
        validate_mapping({"date": "a"}, headers)
    with pytest.raises(MappingError, match="one role"):
        validate_mapping({"date": "a", "revenue": "a"}, headers)
    with pytest.raises(MappingError, match="not found"):
        validate_mapping({"date": "a", "revenue": "zzz"}, headers)


def test_canonical_flags_and_derived_revenue(retail, canonical):
    raw, meta = retail
    df, report, _ = canonical
    assert report["revenue_derived"] and report["rows_in"] == len(raw)
    assert (df["revenue"] - df["units"] * df["unitPrice"]).abs().max() < 1e-9
    assert report["cancel_prefix_used"]
    assert int(df["is_return"].sum()) == meta["n_cancel_rows"]
    assert int(df["is_exact_duplicate"].sum()) == meta["n_dups"]
    # stock adjustments (negative quantity at price 0) are NOT customer returns
    adj = df[(df["unitPrice"] == 0) & (df["units"] < 0)]
    assert len(adj) > 0 and not adj["is_return"].any() and adj["is_nonpositive_price"].all()
    assert df["is_missing_customer"].sum() > 2000
    assert df["customerId"].dropna().str.match(r"^\d+$").all()   # "12001.0" -> "12001"


def test_raw_is_not_mutated(retail):
    raw = retail[0].astype(str)
    before = raw.copy()
    build_canonical(raw, suggest_mapping(list(raw.columns)))
    pd.testing.assert_frame_equal(raw, before)


def test_invalid_dates_reported():
    raw = pd.DataFrame({"d": ["2024-01-01", "not a date", "2024-01-03"], "r": ["1", "2", "3"]})
    df, report = build_canonical(raw, {"date": "d", "revenue": "r"})
    assert report["invalid_dates"] == 1 and len(df) == 2
