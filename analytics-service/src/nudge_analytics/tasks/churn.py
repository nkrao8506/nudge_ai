"""Customer churn template (validated on Online Retail II).

Fixed by the template: churn = no purchase in the next N days among customers active in the last L days;
monthly snapshots; features computed only from data before the cutoff T; forward-in-time validation; a
recency-only baseline; scores reported as relative risk bands.
Chosen from the data: N (from the customer's own purchase-gap distribution), L = 2N, and LR vs gradient boosting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ..cleaning import apply_cleaning
from ..errors import InsufficientDataError

CANDIDATE_WINDOWS = (30, 60, 90, 120, 180)
MAX_GAP_SHARE = 0.20      # N = smallest candidate window that fewer than 20% of normal purchase gaps exceed
HGB_MARGIN = 0.02         # gradient boosting must beat logistic regression by 0.02 AUC to be chosen
MIN_SNAPSHOTS = 4
FEATURES = ["recency_days", "tenure_days", "n_invoices", "monetary_total", "avg_order_value", "avg_lines",
            "n_inv_30d", "amount_30d", "n_inv_90d", "amount_90d", "n_inv_180d", "amount_180d",
            "avg_gap_days", "recency_over_gap", "n_cancel_inv_180d"]


def slog(a):
    """Signed log transform. Module-level so a fitted pipeline can be pickled and loaded by the API later."""
    return np.sign(a) * np.log1p(np.abs(a))


def purchase_tables(df: pd.DataFrame, cleaning: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "customerId" not in df.columns:
        raise InsufficientDataError("Map a Customer ID column to enable churn prediction.")
    d = apply_cleaning(df, cleaning, keep_returns=True)
    d = d[d["customerId"].notna()].copy()
    if "orderId" not in d.columns:
        d["orderId"] = d["customerId"] + "|" + d["date"].dt.strftime("%Y-%m-%d")  # order = customer-day
    buy = d[(~d["is_return"]) & (d["revenue"] > 0)]
    inv = (buy.groupby(["customerId", "orderId"], as_index=False)
              .agg(date=("date", "min"), amount=("revenue", "sum"), n_lines=("revenue", "size"))
              .sort_values(["customerId", "date"]).reset_index(drop=True))
    ret = (d[d["is_return"]].groupby(["customerId", "orderId"], as_index=False).agg(date=("date", "min")))
    return inv, ret


def infer_window(inv: pd.DataFrame) -> tuple[int, str]:
    gaps = inv.groupby("customerId")["date"].diff().dt.total_seconds().dropna() / 86400
    if len(gaps) < 50:
        return 90, "default (fewer than 50 repeat purchases to infer from)"
    for n in CANDIDATE_WINDOWS:
        if (gaps > n).mean() <= MAX_GAP_SHARE:
            return n, f"smallest window that at most {int(MAX_GAP_SHARE * 100)}% of repeat-purchase gaps exceed"
    return CANDIDATE_WINDOWS[-1], "longest candidate window (repeat-purchase gaps are very long)"


def snapshot_dates(first: pd.Timestamp, last: pd.Timestamp, n: int, l: int) -> pd.DatetimeIndex:
    start = first + pd.Timedelta(days=l)
    start = start.to_period("M").to_timestamp()
    if start < first + pd.Timedelta(days=l):
        start = start + pd.offsets.MonthBegin(1)
    end = last - pd.Timedelta(days=n)
    if start > end:
        return pd.DatetimeIndex([])
    return pd.date_range(start, end, freq="MS")


def build_snapshot(inv: pd.DataFrame, ret: pd.DataFrame, T: pd.Timestamp, n: int, l: int,
                   with_label: bool = True) -> pd.DataFrame:
    T = pd.Timestamp(T)
    h = inv[inv["date"] < T].copy()                      # features only see the past
    h["age"] = (T - h["date"]).dt.total_seconds() / 86400
    pop = h.loc[h["age"] <= l, "customerId"].unique()
    h = h[h["customerId"].isin(pop)].sort_values(["customerId", "date"])
    cols = ["customerId", *FEATURES, "T"] + (["churn"] if with_label else [])
    if h.empty:
        return pd.DataFrame(columns=cols)
    g = h.groupby("customerId")
    X = pd.DataFrame({
        "recency_days": g["age"].min(), "tenure_days": g["age"].max(), "n_invoices": g.size(),
        "monetary_total": g["amount"].sum(), "avg_order_value": g["amount"].mean(), "avg_lines": g["n_lines"].mean(),
    })
    for w in (30, 90, 180):
        s = h[h["age"] <= w].groupby("customerId")
        X[f"n_inv_{w}d"] = s.size()
        X[f"amount_{w}d"] = s["amount"].sum()
        X[[f"n_inv_{w}d", f"amount_{w}d"]] = X[[f"n_inv_{w}d", f"amount_{w}d"]].fillna(0)
    gap = g["date"].diff().dt.total_seconds() / 86400
    X["avg_gap_days"] = gap.groupby(h["customerId"]).mean()
    X["recency_over_gap"] = (X["recency_days"] / X["avg_gap_days"]).replace([np.inf, -np.inf], np.nan)
    c = ret[(ret["date"] < T) & (ret["date"] >= T - pd.Timedelta(days=180))]
    X["n_cancel_inv_180d"] = c.groupby("customerId")["orderId"].nunique()
    X["n_cancel_inv_180d"] = X["n_cancel_inv_180d"].fillna(0)
    if with_label:
        fut = inv.loc[(inv["date"] >= T) & (inv["date"] < T + pd.Timedelta(days=n)), "customerId"].unique()
        X["churn"] = (~X.index.isin(fut)).astype(int)
    X["T"] = T
    X = X.reset_index()
    X[FEATURES] = X[FEATURES].astype("float64")
    return X[cols]


def _lr():
    return make_pipeline(FunctionTransformer(slog), SimpleImputer(strategy="median", add_indicator=True),
                         StandardScaler(), LogisticRegression(max_iter=2000))


def _hgb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          early_stopping=False, random_state=0)


def _auc_ci(y: np.ndarray, p: np.ndarray, reps: int = 300) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def churn_inputs(df: pd.DataFrame, cleaning: dict, window_days: int | None = None, recency_days: int | None = None):
    inv, ret = purchase_tables(df, cleaning)
    if inv.empty:
        raise InsufficientDataError("No purchase lines with a customer ID remain after cleaning.")
    if window_days:
        n, n_rule = int(window_days), "set by the user"
    else:
        n, n_rule = infer_window(inv)
    l = int(recency_days) if recency_days else 2 * n
    return inv, ret, n, l, n_rule


def run_churn(df: pd.DataFrame, cleaning: dict, window_days: int | None = None,
              recency_days: int | None = None, top_n: int = 100) -> dict:
    inv, ret, n, l, n_rule = churn_inputs(df, cleaning, window_days, recency_days)
    first, last = inv["date"].min(), inv["date"].max()
    Ts = snapshot_dates(first, last, n, l)
    if len(Ts) < MIN_SNAPSHOTS:
        raise InsufficientDataError(
            f"Churn needs at least {MIN_SNAPSHOTS} monthly snapshots of history; with a {n}-day churn window and "
            f"{l}-day recency rule this dataset gives {len(Ts)}. Upload a longer history or shorten the window.")
    snaps = pd.concat([build_snapshot(inv, ret, T, n, l) for T in Ts], ignore_index=True)
    snaps = snaps[snaps["customerId"].notna()]

    origin = Ts[-1]
    tr = snaps[snaps["T"] <= origin - pd.Timedelta(days=n)]    # training label windows end before the validation cutoff
    va = snaps[snaps["T"] == origin]
    if tr["T"].nunique() < 2 or len(va) < 50 or va["churn"].nunique() < 2 or tr["churn"].nunique() < 2:
        raise InsufficientDataError("Too few customers or too little variation in churn to validate a model.")
    ytr, yva = tr["churn"].values, va["churn"].values

    lr = _lr().fit(tr[FEATURES], ytr)
    p_lr = lr.predict_proba(va[FEATURES])[:, 1]
    hg = _hgb().fit(tr[FEATURES], ytr)
    p_hg = hg.predict_proba(va[FEATURES])[:, 1]
    rec = _lr().fit(tr[["recency_days"]], ytr)
    p_rec = rec.predict_proba(va[["recency_days"]])[:, 1]
    auc = {"logistic_regression": float(roc_auc_score(yva, p_lr)),
           "hist_gradient_boosting": float(roc_auc_score(yva, p_hg)),
           "recency_baseline": float(roc_auc_score(yva, p_rec))}
    chosen = "hist_gradient_boosting" if auc["hist_gradient_boosting"] > auc["logistic_regression"] + HGB_MARGIN \
        else "logistic_regression"
    p_va = p_hg if chosen == "hist_gradient_boosting" else p_lr
    k = max(1, int(0.1 * len(yva)))
    top = float(yva[np.argsort(-p_va)[:k]].mean())
    lo, hi = _auc_ci(yva, p_va)
    base_rate = float(yva.mean())

    # final model on every labelled snapshot, scored as of the day after the last observation
    final = (_hgb() if chosen == "hist_gradient_boosting" else _lr()).fit(snaps[FEATURES], snaps["churn"].values)
    T_now = last.normalize() + pd.Timedelta(days=1)
    cur = build_snapshot(inv, ret, T_now, n, l, with_label=False)
    if cur.empty:
        raise InsufficientDataError("No customers were active recently enough to score.")
    score = final.predict_proba(cur[FEATURES])[:, 1]
    order = np.argsort(-score)
    rank = np.empty(len(score), dtype=int)
    rank[order] = np.arange(len(score))
    share = rank / len(score)
    band = np.where(share < 0.2, "High", np.where(share < 0.5, "Medium", "Low"))
    cur = cur.assign(score=score, band=band).sort_values("score", ascending=False)
    customers = [{
        "customerId": str(r.customerId), "score": round(float(r.score), 3), "band": r.band,
        "recencyDays": round(float(r.recency_days), 1), "invoices180d": int(r.n_inv_180d),
        "amount180d": round(float(r.amount_180d), 2),
        "avgGapDays": None if pd.isna(r.avg_gap_days) else round(float(r.avg_gap_days), 1),
    } for r in cur.head(int(top_n)).itertuples()]

    effects = []
    if chosen == "logistic_regression":
        coef = final.named_steps["logisticregression"].coef_[0]
        imp = final.named_steps["simpleimputer"]
        idx = list(imp.indicator_.features_) if imp.indicator_ is not None else []
        names = FEATURES + [f"{FEATURES[i]}_missing" for i in idx]
        effects = [{"feature": nm, "coefficient": round(float(c), 3)}
                   for nm, c in sorted(zip(names, coef), key=lambda t: -abs(t[1]))[:8]]

    warnings = []
    if not 0.05 <= base_rate <= 0.95:
        warnings.append("The churn rate in the validation period is extreme; metrics are less informative.")
    gap = float(p_va.mean() - base_rate)
    if abs(gap) > 0.05:
        warnings.append(f"Predicted churn averages {p_va.mean():.2f} against {base_rate:.2f} observed in the validation "
                        "period (base-rate shift). Use scores as risk ranks and bands, not as probabilities.")
    if len(tr["T"].unique()) < 4:
        warnings.append("Fewer than 4 training snapshots; treat the result as indicative.")

    return {
        "params": {"windowDays": n, "windowRule": n_rule, "recencyDays": l,
                   "definition": f"Churn = no purchase in the {n} days after the cutoff, among customers who purchased "
                                 f"in the {l} days before it."},
        "validation": {
            "scheme": "forward in time: trained on earlier monthly snapshots, validated on the latest snapshot whose label window is complete",
            "origin": origin.strftime("%Y-%m-%d"), "nTrain": int(len(tr)), "nValidation": int(len(va)),
            "baseRate": round(base_rate, 3),
            "auc": {k_: round(v, 3) for k_, v in auc.items()},
            "chosenModel": chosen,
            "chosenAuc": round(auc[chosen], 3), "chosenAucCI95": [round(lo, 3), round(hi, 3)],
            "gainOverRecencyBaseline": round(auc[chosen] - auc["recency_baseline"], 3),
            "topDecileChurnRate": round(top, 3), "topDecileLift": round(top / base_rate, 2) if base_rate else None,
            "brier": round(float(brier_score_loss(yva, p_va)), 3),
            "meanPredicted": round(float(p_va.mean()), 3),
            "selectionRule": f"gradient boosting is chosen only if it beats logistic regression by more than {HGB_MARGIN} AUC",
        },
        "scoring": {
            "asOf": T_now.strftime("%Y-%m-%d"), "population": int(len(cur)),
            "bandCounts": {b: int((cur["band"] == b).sum()) for b in ("High", "Medium", "Low")},
            "scoreNote": "Scores rank customers by relative risk. They are not calibrated probabilities.",
            "customers": customers,
        },
        "model": {"features": FEATURES, "effects": effects},
        "warnings": warnings,
        "limitations": [
            "Churn means silence for the window, not a confirmed lost customer.",
            "Only rows with a customer ID can be scored.",
            "Validated on one forward-in-time origin; performance on other periods or businesses may differ.",
            "The model does not know about seasonality, promotions or customer type beyond purchase history.",
        ],
    }
