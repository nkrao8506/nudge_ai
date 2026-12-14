from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .capabilities import evaluate_capabilities
from .cleaning import issues_report, merge_cleaning
from .errors import NudgeError
from .profiling import profile_dataset
from .schemas import AnomalyRequest, ChurnRequest, CleaningRequest, ForecastRequest, MappingRequest, fail, ok
from .store import DatasetStore
from .tasks import run_anomaly, run_churn, run_forecast


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Nudge.ai analytics service", version=__version__)
    origins = os.getenv("NUDGE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])
    store = DatasetStore(Path(data_dir or os.getenv("NUDGE_DATA_DIR", "data/uploads")))

    @app.exception_handler(NudgeError)
    async def _nudge(_: Request, exc: NudgeError):
        return JSONResponse(status_code=exc.status_code, content=fail(str(exc)))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return JSONResponse(status_code=422, content=fail(f"Invalid request: {where} {first.get('msg', '')}".strip()))

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return JSONResponse(status_code=exc.status_code, content=fail(str(exc.detail)))

    def _state(dataset_id: str):
        meta = store.meta(dataset_id)
        df, report = store.canonical(dataset_id)
        cleaning = merge_cleaning(meta.get("cleaning"), None)
        return meta, df, report, cleaning

    @app.get("/health")
    def health():
        return ok({"status": "ok", "version": __version__})

    @app.post("/datasets")
    async def upload(file: UploadFile = File(...)):
        meta = store.create(file.filename or "upload.csv", await file.read())
        preview = store.raw_frame(meta["id"]).head(5).fillna("").to_dict(orient="records")
        return ok({**{k: meta[k] for k in ("id", "filename", "rows", "columns", "suggestedMapping")},
                   "preview": preview}, "File stored unchanged. Confirm the column mapping next.")

    @app.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: str):
        meta = store.meta(dataset_id)
        return ok({k: meta[k] for k in ("id", "filename", "rows", "columns", "suggestedMapping", "mapping", "cleaning")})

    @app.delete("/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        store.delete(dataset_id)
        return ok(None, "Dataset deleted.")

    @app.put("/datasets/{dataset_id}/mapping")
    def put_mapping(dataset_id: str, body: MappingRequest):
        df, report = store.set_mapping(dataset_id, body.mapping)
        meta = store.meta(dataset_id)
        cleaning = merge_cleaning(meta.get("cleaning"), None)
        return ok({"profile": profile_dataset(df, report), "issues": issues_report(df, cleaning),
                   "capabilities": evaluate_capabilities(df, cleaning)}, "Mapping confirmed.")

    @app.get("/datasets/{dataset_id}/issues")
    def get_issues(dataset_id: str):
        _, df, _, cleaning = _state(dataset_id)
        return ok({"issues": issues_report(df, cleaning), "cleaning": cleaning})

    @app.put("/datasets/{dataset_id}/cleaning")
    def put_cleaning(dataset_id: str, body: CleaningRequest):
        meta = store.meta(dataset_id)
        cleaning = merge_cleaning(meta.get("cleaning"), body.model_dump())
        store.set_cleaning(dataset_id, cleaning)
        _, df, _, cleaning = _state(dataset_id)
        return ok({"issues": issues_report(df, cleaning), "cleaning": cleaning,
                   "capabilities": evaluate_capabilities(df, cleaning)}, "Cleaning choices saved.")

    @app.get("/datasets/{dataset_id}/capabilities")
    def get_capabilities(dataset_id: str):
        _, df, _, cleaning = _state(dataset_id)
        return ok(evaluate_capabilities(df, cleaning))

    @app.post("/datasets/{dataset_id}/tasks/churn")
    def churn(dataset_id: str, body: ChurnRequest):
        _, df, _, cleaning = _state(dataset_id)
        return ok(run_churn(df, cleaning, body.windowDays, body.recencyDays, body.topN))

    @app.post("/datasets/{dataset_id}/tasks/forecast")
    def forecast(dataset_id: str, body: ForecastRequest):
        from .cleaning import apply_cleaning
        _, df, _, cleaning = _state(dataset_id)
        return ok(run_forecast(apply_cleaning(df, cleaning), body.metric, body.horizon, body.segmentType, body.segmentId))

    @app.post("/datasets/{dataset_id}/tasks/anomaly")
    def anomaly(dataset_id: str, body: AnomalyRequest):
        from .cleaning import apply_cleaning
        _, df, _, cleaning = _state(dataset_id)
        return ok(run_anomaly(apply_cleaning(df, cleaning), body.metric, body.zThreshold, body.topN, body.contamination))

    return app
