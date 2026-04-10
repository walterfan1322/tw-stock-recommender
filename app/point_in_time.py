from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.config import get_settings
from app.tft_dataset import load_feature_cache


@dataclass
class PointInTimeRequest:
    start: str
    end: str
    horizon: int = 20
    required_columns: list[str] = field(default_factory=list)
    optional_columns: list[str] = field(default_factory=list)
    symbols: list[str] | None = None
    include_labels: bool = True


def load_point_in_time_features(
    start: str,
    end: str,
    columns: list[str],
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    settings = get_settings()
    needed_cols = list(dict.fromkeys(["trade_date", "symbol", "close", *columns]))
    df = load_feature_cache(
        settings.feature_cache_dir,
        start=start,
        end=end,
        columns=needed_cols,
    )
    if df.empty:
        return df

    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str))
    if symbols:
        wanted = {str(symbol) for symbol in symbols}
        df = df[df["symbol"].astype(str).isin(wanted)].copy()
    return df.sort_values(["symbol", "trade_date"]).reset_index(drop=True)


def build_point_in_time_dataset(request: PointInTimeRequest) -> tuple[pd.DataFrame, str | None]:
    if request.horizon <= 0:
        raise ValueError("horizon must be positive")

    required_columns = list(dict.fromkeys(request.required_columns))
    optional_columns = [
        column for column in dict.fromkeys(request.optional_columns)
        if column not in required_columns
    ]

    df = load_point_in_time_features(
        request.start,
        request.end,
        required_columns + optional_columns,
        symbols=request.symbols,
    )
    if df.empty:
        return pd.DataFrame(), None

    grouped = df.groupby("symbol", group_keys=False)
    label_col = f"label_ret_fwd_{request.horizon}d"
    if request.include_labels:
        df["close_fwd"] = grouped["close"].shift(-request.horizon)
        df[label_col] = df["close_fwd"] / df["close"] - 1

    keep_columns = ["trade_date", "symbol", *required_columns, *optional_columns]
    if request.include_labels:
        keep_columns.append(label_col)
    keep_columns = [column for column in keep_columns if column in df.columns]

    import numpy as _np
    dataset = df[keep_columns].copy()
    _num_cols = dataset.select_dtypes(include="number").columns
    for _c in _num_cols:
        _mask = _np.isinf(dataset[_c].to_numpy(dtype=float, na_value=0.0))
        if _mask.any():
            dataset.loc[_mask, _c] = pd.NA

    required_non_keys = [column for column in required_columns if column in dataset.columns]
    required_for_drop = list(required_non_keys)
    if request.include_labels and label_col in dataset.columns:
        required_for_drop.append(label_col)
    if required_for_drop:
        dataset = dataset.dropna(subset=required_for_drop)

    for column in optional_columns:
        if column in dataset.columns:
            dataset[column] = dataset[column].fillna(0.0)

    return dataset.reset_index(drop=True), (label_col if request.include_labels else None)


def summarize_point_in_time_dataset(
    dataset: pd.DataFrame,
    label_col: str | None = None,
) -> dict:
    if dataset.empty:
        return {
            "row_count": 0,
            "symbol_count": 0,
            "date_range": {"start": None, "end": None},
            "columns": [],
            "label_column": label_col,
        }

    trade_dates = pd.to_datetime(dataset["trade_date"])
    return {
        "row_count": int(len(dataset)),
        "symbol_count": int(dataset["symbol"].nunique()),
        "date_range": {
            "start": str(trade_dates.min().date()),
            "end": str(trade_dates.max().date()),
        },
        "columns": list(dataset.columns),
        "label_column": label_col,
    }


def _normalize_output_format(
    output_path: str | Path | None = None,
    file_format: str | None = None,
) -> str:
    if file_format:
        normalized = file_format.strip().lower()
    elif output_path:
        normalized = Path(output_path).suffix.lstrip(".").lower()
    else:
        normalized = "parquet"

    if normalized not in {"parquet", "csv"}:
        raise ValueError("file_format must be parquet or csv")
    return normalized


def _default_output_path(request: PointInTimeRequest, file_format: str) -> Path:
    root = Path(__file__).resolve().parent.parent
    artifact_dir = root / "artifacts" / "feature_store"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    symbol_scope = "all" if not request.symbols else f"{len(request.symbols)}syms"
    label_scope = "labels" if request.include_labels else "nolabels"
    return artifact_dir / (
        f"pit_{request.start}_{request.end}_h{request.horizon}_{symbol_scope}_{label_scope}.{file_format}"
    )


def export_point_in_time_dataset(
    request: PointInTimeRequest,
    output_path: str | Path | None = None,
    file_format: str | None = None,
) -> dict:
    dataset, label_col = build_point_in_time_dataset(request)
    summary = summarize_point_in_time_dataset(dataset, label_col)
    export_format = _normalize_output_format(output_path, file_format)

    if dataset.empty:
        return {
            **summary,
            "exported": False,
            "file_format": export_format,
            "artifact_path": None,
        }

    resolved_path = Path(output_path).expanduser() if output_path else _default_output_path(request, export_format)
    if not resolved_path.is_absolute():
        root = Path(__file__).resolve().parent.parent
        resolved_path = (root / resolved_path).resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    if export_format == "parquet":
        dataset.to_parquet(resolved_path, index=False)
    else:
        dataset.to_csv(resolved_path, index=False)

    return {
        **summary,
        "exported": True,
        "file_format": export_format,
        "artifact_path": str(resolved_path),
    }
