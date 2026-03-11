from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Dict, Optional
from uuid import uuid4

import pandas as pd

from .models import ColumnMeta, DatasetPreview


@dataclass
class StoredDataset:
    id: str
    df: pd.DataFrame


class DatasetRegistry:
    def __init__(self) -> None:
        self._datasets: Dict[str, StoredDataset] = {}
        self._lock = RLock()

    def add(self, df: pd.DataFrame) -> StoredDataset:
        dataset_id = str(uuid4())
        stored = StoredDataset(id=dataset_id, df=df)
        with self._lock:
            self._datasets[dataset_id] = stored
        return stored

    def get(self, dataset_id: str) -> Optional[StoredDataset]:
        with self._lock:
            return self._datasets.get(dataset_id)

    def get_preview(self, dataset_id: str, limit: int = 20) -> DatasetPreview:
        stored = self.get(dataset_id)
        if stored is None:
            raise KeyError(f"Dataset {dataset_id} not found")

        df = stored.df
        limited = df.head(limit)

        def kind_from_dtype(dtype: str) -> str:
            if dtype.startswith("int") or dtype.startswith("float"):
                return "numeric"
            if "datetime" in dtype:
                return "datetime"
            return "text"

        columns = [
            ColumnMeta(name=str(col), dtype=str(dtype), kind=kind_from_dtype(str(dtype)))
            for col, dtype in df.dtypes.items()
        ]

        rows = limited.to_dict(orient="records")

        return DatasetPreview(
            dataset_id=stored.id,
            columns=columns,
            rows=rows,
            row_count=int(len(df)),
        )


registry = DatasetRegistry()

