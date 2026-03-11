from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd


NUMERIC_CANDIDATES = ("revenue", "sales", "amount", "total", "value")
CATEGORY_CANDIDATES = ("region", "salesperson", "rep", "category", "product")
DATE_CANDIDATES = ("date", "order_date", "invoice_date")


def _normalize_col(col: str) -> str:
    return col.strip().lower().replace(" ", "_")


def detect_numeric_column(df: pd.DataFrame) -> Optional[str]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        return None
    for cand in NUMERIC_CANDIDATES:
        for col in numeric_cols:
            if cand in _normalize_col(str(col)):
                return str(col)
    return str(numeric_cols[0])


def detect_category_column(df: pd.DataFrame) -> Optional[str]:
    candidates = []
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_categorical_dtype(df[col]):
            candidates.append(str(col))
    if not candidates:
        return None
    for cand in CATEGORY_CANDIDATES:
        for col in candidates:
            if cand in _normalize_col(str(col)):
                return col
    return candidates[0]


def detect_date_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        normalized = _normalize_col(str(col))
        if any(cand in normalized for cand in DATE_CANDIDATES):
            try:
                pd.to_datetime(df[col])
                return str(col)
            except Exception:
                continue
    for col in df.columns:
        series = df[col]
        try:
            parsed = pd.to_datetime(series)
        except Exception:
            continue
        if parsed.notna().mean() > 0.8:
            return str(col)
    return None


def top_by_category(
    df: pd.DataFrame, cat_col: str, value_col: str, top_n: int = 5
) -> pd.DataFrame:
    grouped = (
        df.groupby(cat_col)[value_col]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )
    return grouped


def aggregate_by_month(
    df: pd.DataFrame, date_col: str, value_col: str
) -> Tuple[pd.DataFrame, str]:
    date_series = pd.to_datetime(df[date_col], errors="coerce")
    tmp = df.copy()
    tmp["_parsed_date"] = date_series
    tmp = tmp.dropna(subset=["_parsed_date"])
    if tmp.empty:
        return tmp, "month"

    tmp["__year_month"] = tmp["_parsed_date"].dt.to_period("M").dt.to_timestamp()
    grouped = (
        tmp.groupby("__year_month")[value_col]
            .sum()
            .reset_index()
            .rename(columns={"__year_month": "month"})
    )
    return grouped, "month"

