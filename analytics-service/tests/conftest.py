"""Synthetic Online-Retail-shaped data with known, planted structure (so tests can check recovery)."""
import io

import numpy as np
import pandas as pd
import pytest

from nudge_analytics.canonical import build_canonical, suggest_mapping

PRODUCTS = [(f"P{i:03d}", f"PRODUCT {i}", 2.0 + (i * 7) % 25) for i in range(30)]


def make_retail(seed: int = 0, n_customers: int = 600, days: int = 730):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2010-01-04")
    rows, inv_no = [], 500000

    def add_invoice(date, cid, n_lines, invoice=None):
        nonlocal inv_no
        inv_no += 1
        inv = invoice or str(inv_no)
        picks = rng.choice(len(PRODUCTS), size=n_lines, replace=False)
        for k in picks:
            code, desc, price = PRODUCTS[k]
            qty = int(np.clip(rng.lognormal(1.5, 0.8), 1, 200))
            rows.append([inv, code, desc, qty, date, price, cid, "United Kingdom"])
        return inv

    for c in range(n_customers):
        cid = f"{12000 + c}.0"
        t = float(rng.integers(0, 400))
        gap_mean = rng.uniform(10, 70)
        stop = t + rng.integers(60, 700) if rng.random() < 0.5 else 1e9   # half of the customers stop buying
        while t < days and t < stop:
            d = start + pd.Timedelta(days=int(t))
            if d.dayofweek >= 5 and rng.random() < 0.85:
                d = d + pd.Timedelta(days=7 - d.dayofweek)            # weekend demand shifts to Monday
            d = d + pd.Timedelta(hours=int(rng.integers(8, 17)), minutes=int(rng.integers(0, 60)))
            inv = add_invoice(d, cid, int(rng.integers(1, 6)))
            if rng.random() < 0.02:                                   # a cancellation of one line
                code, desc, price = PRODUCTS[int(rng.integers(0, len(PRODUCTS)))]
                rows.append(["C" + inv, code, desc, -int(rng.integers(1, 5)), d + pd.Timedelta(days=2), price, cid, "United Kingdom"])
            t += max(1.0, float(rng.exponential(gap_mean)))

    for _ in range(2500):                                             # guest checkouts, no customer id
        d = start + pd.Timedelta(days=int(rng.integers(0, days)), hours=int(rng.integers(8, 17)))
        add_invoice(d, None, int(rng.integers(1, 3)))

    for _ in range(30):                                               # zero price rows, some negative quantity
        d = start + pd.Timedelta(days=int(rng.integers(0, days)), hours=9, minutes=int(rng.integers(0, 60)))
        code, desc, _ = PRODUCTS[int(rng.integers(0, len(PRODUCTS)))]
        rows.append([str(inv_no := inv_no + 1), code, "damaged", -int(rng.integers(1, 20)), d, 0.0, None, "United Kingdom"])

    spike_date = start + pd.Timedelta(days=400)
    if spike_date.dayofweek >= 5:
        spike_date += pd.Timedelta(days=7 - spike_date.dayofweek)
    for _ in range(150):                                              # a promotion-like spike day
        add_invoice(spike_date + pd.Timedelta(hours=int(rng.integers(8, 17)), minutes=int(rng.integers(0, 60))),
                    f"{12000 + int(rng.integers(0, n_customers))}.0", int(rng.integers(3, 6)))

    huge = []
    for k in range(3):                                                # three absurd line quantities
        d = start + pd.Timedelta(days=int(100 + 150 * k), hours=11)
        inv_no += 1
        rows.append([str(inv_no), PRODUCTS[k][0], PRODUCTS[k][1], 5000, d, PRODUCTS[k][2], "12010.0", "United Kingdom"])
        huge.append(str(inv_no))

    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
                                     "Price", "Customer ID", "Country"])
    dup_idx = rng.choice(len(df), size=60, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)         # 60 exact duplicate rows
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    meta = {"spike_date": spike_date.strftime("%Y-%m-%d"), "huge_invoices": huge, "n_dups": 60,
            "n_cancel_rows": int(df["Invoice"].str.startswith("C").sum())}
    return df, meta


@pytest.fixture(scope="session")
def retail():
    return make_retail()


@pytest.fixture(scope="session")
def retail_csv(retail):
    buf = io.StringIO()
    retail[0].to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture(scope="session")
def canonical(retail):
    raw = retail[0].astype(str).replace({"nan": None, "None": None})
    mapping = suggest_mapping(list(raw.columns))
    df, report = build_canonical(raw, mapping)
    return df, report, mapping
