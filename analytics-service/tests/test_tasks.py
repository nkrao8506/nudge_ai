import numpy as np
import pandas as pd
import pytest

from nudge_analytics.capabilities import evaluate_capabilities
from nudge_analytics.cleaning import DEFAULT_CLEANING, apply_cleaning, issues_report
from nudge_analytics.errors import InsufficientDataError
from nudge_analytics.tasks import churn as churn_mod
from nudge_analytics.tasks import run_anomaly, run_churn, run_forecast
from nudge_analytics.tasks.forecast import daily_series


@pytest.fixture(scope="module")
def sales(canonical):
    return apply_cleaning(canonical[0], DEFAULT_CLEANING)


def test_cleaning_toggles(canonical):
    df = canonical[0]
    issues = {i["key"]: i for i in issues_report(df, DEFAULT_CLEANING)}
    assert issues["exact_duplicates"]["rows"] == 60 and issues["exact_duplicates"]["excluded"]
    assert not issues["missing_customer"]["excluded"]           # a missing customer ID does not invalidate a sale
    kept = apply_cleaning(df, DEFAULT_CLEANING)
    assert not kept["is_return"].any() and not kept["is_exact_duplicate"].any() and not kept["is_nonpositive_price"].any()
    with_returns = apply_cleaning(df, {**DEFAULT_CLEANING, "exclude_returns": False})
    assert with_returns["is_return"].sum() > 0


def test_capabilities_full_dataset(canonical):
    caps = {c["task"]: c for c in evaluate_capabilities(canonical[0], DEFAULT_CLEANING)}
    assert caps["churn"]["status"] == "available" and caps["churn"]["defaults"]["windowDays"] in churn_mod.CANDIDATE_WINDOWS
    assert caps["forecast"]["status"] == "available" and caps["anomaly"]["status"] == "available"


def test_capabilities_explain_what_is_missing(canonical):
    df = canonical[0].drop(columns=["customerId", "is_missing_customer"])
    caps = {c["task"]: c for c in evaluate_capabilities(df, DEFAULT_CLEANING)}
    assert caps["churn"]["status"] == "unavailable" and caps["churn"]["missingRoles"] == ["customerId"]
    assert caps["forecast"]["status"] == "available"


def test_capabilities_short_history(canonical):
    df = canonical[0]
    short = df[df["date"] < df["date"].min() + pd.Timedelta(days=20)]
    caps = {c["task"]: c for c in evaluate_capabilities(short, DEFAULT_CLEANING)}
    assert caps["churn"]["status"] == "unavailable" and caps["forecast"]["status"] == "unavailable"


# ---------------- forecasting ----------------
def test_forecast_output_contract_and_selection(sales):
    out = run_forecast(sales, "revenue", 14)
    kinds = [r["kind"] for r in out["rows"]]
    assert kinds.count("actual") == 30 and kinds.count("forecast") == 14 and not out["insufficient"]
    for r in out["rows"]:
        assert set(r) == {"date", "label", "actual", "forecast", "lower", "upper", "kind"}
    fc = [r for r in out["rows"] if r["kind"] == "forecast"]
    assert all(r["lower"] <= r["forecast"] <= r["upper"] and r["lower"] >= 0 for r in fc)
    cand = {c["name"]: c["wape"] for c in out["selection"]["candidates"]}
    chosen = out["selection"]["chosen"]
    assert cand[chosen] <= cand["moving_average_7"] + 1e-9        # never worse than the baseline it is compared to
    assert out["method"]["limitations"]


def test_forecast_picks_up_weekly_pattern(sales):
    out = run_forecast(sales, "revenue", 14)
    cand = {c["name"]: c["wape"] for c in out["selection"]["candidates"]}
    assert cand["seasonal_mean_4w"] < cand["moving_average_7"]    # planted weekday pattern is learnable


def test_forecast_segments_and_metrics(sales):
    out = run_forecast(sales, "units", 7, "product", "P001")
    assert out["segmentId"] == "P001" and out["historicalCount"] > 28
    assert run_forecast(sales, "orders", 7)["metric"] == "orders"


def test_forecast_insufficient_history(sales):
    short = sales[sales["date"] < sales["date"].min() + pd.Timedelta(days=10)]
    out = run_forecast(short, "revenue", 7)
    assert out["insufficient"] and "28" in out["message"]


def test_forecast_rejects_bad_input(sales):
    with pytest.raises(InsufficientDataError):
        run_forecast(sales, "profit", 7)
    with pytest.raises(InsufficientDataError):
        run_forecast(sales, "revenue", 365)


def test_daily_series_fills_gaps_with_zero(sales):
    y = daily_series(sales, "revenue")
    assert (y.index == pd.date_range(y.index.min(), y.index.max(), freq="D")).all() and (y >= 0).all()


# ---------------- anomalies ----------------
def test_anomaly_finds_planted_spike_and_huge_lines(retail, sales):
    meta = retail[1]
    out = run_anomaly(sales)
    daily_dates = [a["date"] for a in out["daily"]["anomalies"]]
    assert meta["spike_date"] in daily_dates[:5]
    flagged = {f["orderId"] for f in out["transactions"]["flagged"]}
    assert len(flagged & set(meta["huge_invoices"])) == 3
    assert out["evaluation"]["labelled"] is False and out["limitations"]


def test_anomaly_rate_is_bounded(sales):
    out = run_anomaly(sales, contamination=0.005)
    assert out["transactions"]["flaggedRate"] <= 0.006


# ---------------- churn ----------------
def test_churn_contract_and_quality(canonical):
    out = run_churn(canonical[0], DEFAULT_CLEANING)
    p, v, s = out["params"], out["validation"], out["scoring"]
    assert p["windowDays"] in churn_mod.CANDIDATE_WINDOWS and p["recencyDays"] == 2 * p["windowDays"]
    assert v["chosenAuc"] > 0.6 and v["chosenAuc"] >= v["auc"]["recency_baseline"] - 0.02
    lo, hi = v["chosenAucCI95"]
    assert lo <= v["chosenAuc"] <= hi
    assert sum(s["bandCounts"].values()) == s["population"]
    assert s["bandCounts"]["High"] == pytest.approx(0.2 * s["population"], abs=2)
    scores = [c["score"] for c in s["customers"]]
    assert scores == sorted(scores, reverse=True) and s["customers"][0]["band"] == "High"
    assert out["limitations"] and "calibrated" in s["scoreNote"]


def test_churn_features_never_see_the_future(canonical):
    inv, ret, n, l, _ = churn_mod.churn_inputs(canonical[0], DEFAULT_CLEANING)
    T = pd.Timestamp("2011-06-01")
    before = churn_mod.build_snapshot(inv, ret, T, n, l, with_label=True).set_index("customerId")
    cid = before.index[0]
    future = pd.DataFrame([{"customerId": cid, "orderId": "FUTURE", "date": T + pd.Timedelta(days=1),
                            "amount": 99999.0, "n_lines": 50}])
    inv2 = pd.concat([inv, future], ignore_index=True).sort_values(["customerId", "date"])
    after = churn_mod.build_snapshot(inv2, ret, T, n, l, with_label=True).set_index("customerId")
    pd.testing.assert_frame_equal(before[churn_mod.FEATURES], after[churn_mod.FEATURES])   # features unchanged
    assert after.loc[cid, "churn"] == 0                                                    # label sees the purchase


def test_churn_needs_customer_ids(canonical):
    df = canonical[0].drop(columns=["customerId", "is_missing_customer"])
    with pytest.raises(InsufficientDataError, match="Customer ID"):
        run_churn(df, DEFAULT_CLEANING)


def test_churn_short_history_is_refused_with_reason(canonical):
    df = canonical[0]
    short = df[df["date"] < df["date"].min() + pd.Timedelta(days=200)]
    with pytest.raises(InsufficientDataError, match="snapshots"):
        run_churn(short, DEFAULT_CLEANING)


def test_infer_window_matches_rule():
    # every gap is 10 days -> the smallest candidate window (30) is already enough
    d = pd.date_range("2024-01-01", periods=80, freq="10D")
    inv = pd.DataFrame({"customerId": ["a"] * 80, "date": d})
    assert churn_mod.infer_window(inv)[0] == 30
    # 30% of gaps are 100 days -> 90 is not enough (30% > 20%), 120 is
    gaps = [10] * 70 + [100] * 30
    d2 = pd.to_datetime("2024-01-01") + pd.to_timedelta(pd.Series(gaps).cumsum(), unit="D")
    inv2 = pd.DataFrame({"customerId": ["b"] * 100, "date": d2.values})
    assert churn_mod.infer_window(inv2)[0] == 120


def test_infer_window_default_when_too_few_gaps():
    d = pd.date_range("2024-01-01", periods=10, freq="10D")
    n, why = churn_mod.infer_window(pd.DataFrame({"customerId": ["a"] * 10, "date": d}))
    assert n == 90 and "default" in why
