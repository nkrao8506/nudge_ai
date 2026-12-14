"""Run the full analytics flow on a local .csv/.xlsx without the API (no upload limit, no HTTP timeouts).

    uv run python scripts/run_on_file.py data/raw/online_retail_II.xlsx --out data/reports/service_run.json

Reads every sheet, uses the suggested column mapping and the default cleaning toggles, then prints the profile,
data issues, capabilities and a summary of each task. The raw file is only read, never modified.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nudge_analytics.canonical import build_canonical, suggest_mapping  # noqa: E402
from nudge_analytics.capabilities import evaluate_capabilities  # noqa: E402
from nudge_analytics.cleaning import DEFAULT_CLEANING, apply_cleaning, issues_report  # noqa: E402
from nudge_analytics.errors import NudgeError  # noqa: E402
from nudge_analytics.profiling import profile_dataset  # noqa: E402
from nudge_analytics.store import read_table  # noqa: E402
from nudge_analytics.tasks import run_anomaly, run_churn, run_forecast  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", help="write the full JSON results to this file")
    args = ap.parse_args()

    t0 = time.time()
    path = Path(args.path)
    raw = read_table(path.read_bytes(), path.name)
    print(f"read {len(raw):,} rows in {time.time() - t0:.0f}s; columns: {list(raw.columns)}")
    mapping = suggest_mapping(list(raw.columns))
    print("suggested mapping:", {k: v for k, v in mapping.items() if v})

    df, report = build_canonical(raw, mapping)
    cleaning = dict(DEFAULT_CLEANING)
    results = {"profile": profile_dataset(df, report), "issues": issues_report(df, cleaning),
               "capabilities": evaluate_capabilities(df, cleaning)}
    print("\nPROFILE", json.dumps(results["profile"], indent=1, default=str))
    print("\nISSUES")
    for i in results["issues"]:
        print(f"  {i['label']:32s} {i['rows']:>9,} rows  ({i['share']:.2%})  excluded={i['excluded']}")
    print("\nCAPABILITIES")
    for c in results["capabilities"]:
        print(f"  {c['task']:9s} {c['status']:11s} {' | '.join(c['reasons'])}")

    sales = apply_cleaning(df, cleaning)
    for name, fn in (("churn", lambda: run_churn(df, cleaning)),
                     ("forecast", lambda: run_forecast(sales, "revenue", 14)),
                     ("anomaly", lambda: run_anomaly(sales))):
        t = time.time()
        try:
            results[name] = fn()
        except NudgeError as exc:
            results[name] = {"error": str(exc)}
            print(f"\n{name.upper()} refused: {exc}")
            continue
        print(f"\n{name.upper()} done in {time.time() - t:.0f}s")

    c = results.get("churn", {})
    if "validation" in c:
        v = c["validation"]
        print("  params:", c["params"]["windowDays"], "day window,", c["params"]["recencyDays"], "day recency rule;", c["params"]["windowRule"])
        print(f"  origin {v['origin']} | train {v['nTrain']:,} | validation {v['nValidation']:,} | base rate {v['baseRate']}")
        print(f"  AUC {v['auc']} -> chosen {v['chosenModel']} {v['chosenAuc']} CI95 {v['chosenAucCI95']}")
        print(f"  top-decile churn {v['topDecileChurnRate']} (lift {v['topDecileLift']}) | mean predicted {v['meanPredicted']} | brier {v['brier']}")
        print("  bands:", c["scoring"]["bandCounts"], "| warnings:", c["warnings"])
    f = results.get("forecast", {})
    if "selection" in f:
        print("  chosen:", f["selection"]["chosen"], "| candidates:", f["selection"]["candidates"])
    a = results.get("anomaly", {})
    if "daily" in a:
        print("  top daily anomalies:", a["daily"]["anomalies"][:5])
        tx = a["transactions"]
        print("  transactions flagged:", tx.get("flaggedCount"), "of", tx.get("scored"), "| top:", tx.get("flagged", [])[:3])

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        print("\nfull results written to", out)
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
