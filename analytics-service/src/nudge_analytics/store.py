"""File-backed dataset store. The uploaded file is written once and never modified (raw data is immutable);
the canonical frame is rebuilt from raw + mapping, so every result is reproducible."""
from __future__ import annotations

import io
import json
import uuid
from pathlib import Path

import pandas as pd

from .canonical import build_canonical, suggest_mapping
from .cleaning import DEFAULT_CLEANING
from .errors import MappingError, NotFoundError, StateError

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def read_table(raw: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, dtype=str)
        frames = [df for df in sheets.values() if len(df.columns)]
        if not frames:
            raise MappingError("The workbook has no readable sheets.")
        # all sheets are stacked; overlapping rows between sheets show up as exact duplicates and can be toggled
        return pd.concat(frames, ignore_index=True)
    if name.endswith((".csv", ".txt")):
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), dtype=str, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise MappingError("The file encoding could not be read.")
    raise MappingError("Upload a .csv or .xlsx file.")


class DatasetStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._raw: dict[str, pd.DataFrame] = {}
        self._canonical: dict[str, tuple[str, pd.DataFrame, dict]] = {}

    # ---- paths / metadata ----
    def _dir(self, dataset_id: str) -> Path:
        if not dataset_id.isalnum():
            raise NotFoundError("Dataset not found.")
        p = self.root / dataset_id
        if not p.is_dir():
            raise NotFoundError("Dataset not found.")
        return p

    def meta(self, dataset_id: str) -> dict:
        return json.loads((self._dir(dataset_id) / "meta.json").read_text(encoding="utf-8"))

    def _save_meta(self, dataset_id: str, meta: dict) -> None:
        (self._dir(dataset_id) / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # ---- lifecycle ----
    def create(self, filename: str, content: bytes) -> dict:
        if len(content) > MAX_UPLOAD_BYTES:
            raise MappingError(f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        df = read_table(content, filename)  # validate before storing
        if df.empty or len(df.columns) < 2:
            raise MappingError("The file has no data rows or fewer than two columns.")
        dataset_id = uuid.uuid4().hex[:12]
        d = self.root / dataset_id
        d.mkdir()
        suffix = Path(filename).suffix.lower() or ".csv"
        (d / f"raw{suffix}").write_bytes(content)
        headers = [str(c) for c in df.columns]
        meta = {"id": dataset_id, "filename": filename, "rawFile": f"raw{suffix}", "rows": int(len(df)),
                "columns": headers, "suggestedMapping": suggest_mapping(headers), "mapping": None,
                "cleaning": dict(DEFAULT_CLEANING)}
        self._save_meta(dataset_id, meta)
        self._raw[dataset_id] = df
        return meta

    def raw_frame(self, dataset_id: str) -> pd.DataFrame:
        if dataset_id not in self._raw:
            meta = self.meta(dataset_id)
            self._raw[dataset_id] = read_table((self._dir(dataset_id) / meta["rawFile"]).read_bytes(), meta["rawFile"])
        return self._raw[dataset_id]

    def set_mapping(self, dataset_id: str, mapping: dict[str, str]) -> tuple[pd.DataFrame, dict]:
        meta = self.meta(dataset_id)
        df, report = build_canonical(self.raw_frame(dataset_id), mapping)  # validates the mapping
        meta["mapping"] = {k: v for k, v in mapping.items() if v}
        self._save_meta(dataset_id, meta)
        self._canonical[dataset_id] = (json.dumps(meta["mapping"], sort_keys=True), df, report)
        return df, report

    def canonical(self, dataset_id: str) -> tuple[pd.DataFrame, dict]:
        meta = self.meta(dataset_id)
        if not meta["mapping"]:
            raise StateError("Confirm the column mapping first (PUT /datasets/{id}/mapping).")
        key = json.dumps(meta["mapping"], sort_keys=True)
        cached = self._canonical.get(dataset_id)
        if not cached or cached[0] != key:
            df, report = build_canonical(self.raw_frame(dataset_id), meta["mapping"])
            self._canonical[dataset_id] = (key, df, report)
            cached = self._canonical[dataset_id]
        return cached[1], cached[2]

    def set_cleaning(self, dataset_id: str, cleaning: dict) -> dict:
        meta = self.meta(dataset_id)
        meta["cleaning"] = cleaning
        self._save_meta(dataset_id, meta)
        return cleaning

    def delete(self, dataset_id: str) -> None:
        import shutil
        shutil.rmtree(self._dir(dataset_id))
        self._raw.pop(dataset_id, None)
        self._canonical.pop(dataset_id, None)
