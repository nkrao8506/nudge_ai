"""Request models and the {success, data, message} envelope the frontend services already expect."""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Envelope(BaseModel):
    success: bool
    data: Any = None
    message: str = ""


def ok(data: Any = None, message: str = "") -> dict:
    return {"success": True, "data": data, "message": message}


def fail(message: str) -> dict:
    return {"success": False, "data": None, "message": message}


class MappingRequest(BaseModel):
    mapping: dict[str, str]


class CleaningRequest(BaseModel):
    exclude_exact_duplicates: Optional[bool] = None
    exclude_returns: Optional[bool] = None
    exclude_nonpositive_price: Optional[bool] = None
    exclude_missing_customer: Optional[bool] = None


class ChurnRequest(BaseModel):
    windowDays: Optional[int] = Field(None, ge=14, le=365)
    recencyDays: Optional[int] = Field(None, ge=14, le=730)
    topN: int = Field(100, ge=1, le=1000)


class ForecastRequest(BaseModel):
    metric: str = "revenue"
    horizon: int = Field(14, ge=1, le=90)
    segmentType: str = "all"
    segmentId: Optional[str] = None


class AnomalyRequest(BaseModel):
    metric: str = "revenue"
    zThreshold: float = Field(3.5, ge=2, le=10)
    topN: int = Field(20, ge=1, le=200)
    contamination: float = Field(0.005, gt=0, le=0.1)
