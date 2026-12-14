# Nudge.ai analytics-service

FastAPI service that turns an uploaded retail table into a list of analyses the data can support, and runs them.
Three task templates: **customer churn**, **demand forecasting**, **anomaly detection**.

## Run (Windows PowerShell, uv)

```powershell
cd D:\Dev\Projects\NudgeAI\analytics-service
uv sync                                                          # .venv from pyproject.toml + uv.lock
uv run pytest                                                    # 31 tests on synthetic data
uv run uvicorn nudge_analytics.main:app --reload --app-dir src   # http://127.0.0.1:8000/docs
```

To use an environment you already manage yourself instead of `.venv`, activate it and run
`uv pip install pandas numpy scikit-learn fastapi "uvicorn[standard]" python-multipart openpyxl pytest httpx`.

Uploaded files are stored unchanged under `data/uploads/<id>/` (override with `NUDGE_DATA_DIR`).
CORS allows the Vite dev server (`http://localhost:5173`; override with `NUDGE_CORS_ORIGINS`).

## Flow and endpoints (every response is `{ success, data, message }`)

| Step | Endpoint | Purpose |
|---|---|---|
| 1 | `POST /datasets` (multipart `file`, .csv/.xlsx) | Store raw file, return columns, preview, **suggested mapping** |
| 2 | `PUT /datasets/{id}/mapping` | Confirm column -> role mapping. Returns profile, data issues, **capabilities** |
| 3 | `GET/PUT /datasets/{id}/issues`, `/cleaning` | Per-issue include/exclude toggles (duplicates, returns, non-positive price, missing customer) |
| 4 | `GET /datasets/{id}/capabilities` | Per task: `available` / `caveats` / `unavailable`, with reasons and missing roles |
| 5 | `POST /datasets/{id}/tasks/churn` `{windowDays?, recencyDays?, topN}` | Validation metrics + risk-banded customers |
| 5 | `POST /datasets/{id}/tasks/forecast` `{metric, horizon, segmentType, segmentId}` | Rows in the same shape the frontend chart already uses |
| 5 | `POST /datasets/{id}/tasks/anomaly` `{metric, zThreshold, topN, contamination}` | Flagged days and transactions, with reasons |

Mapping roles reuse the frontend field keys (`date, orderId, product, category, region, channel, units, unitPrice,
revenue, cost`) plus `customerId` and `productId`. Only `date` and a revenue source (`revenue`, or `units` x
`unitPrice`) are required.

## Layout

```
src/nudge_analytics/
  canonical.py     roles, mapping suggestion, canonical frame + row flags
  cleaning.py      issue report and toggles
  capabilities.py  applicability engine (what the data supports, and why not)
  store.py         file-backed dataset store (raw is immutable)
  api.py / main.py FastAPI app
  tasks/           churn.py  forecast.py  anomaly.py   (one template per task)
tests/             synthetic Online-Retail-shaped data with planted structure
```

Existing scripts in `src/` (`inspect_workbook.py`, `profile_data.py`) are untouched.

## Known limits

- Validated on synthetic data only; the churn template has not yet been run on Online Retail II through this service.
- Retail-specific non-product lines (postage, fees, manual adjustments) are not detected generically yet.
- Models are retrained on every request and not persisted; no background jobs, auth or dataset sharing.
- Churn scores are relative risk ranks, not calibrated probabilities.
