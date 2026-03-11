from __future__ import annotations

from enum import Enum
from typing import Any, List, Optional

from pydantic import BaseModel, Field


class DatasetHandle(BaseModel):
    dataset_id: str = Field(..., description="Server-assigned identifier for the uploaded dataset")


class ChatRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    role: ChatRole
    content: str


class ChartType(str, Enum):
    BAR = "bar"
    LINE = "line"


class ChartPoint(BaseModel):
    x: Any
    y: float
    series: Optional[str] = None


class ChartSpec(BaseModel):
    type: ChartType
    x_field: str
    y_field: str
    series_field: Optional[str] = None
    title: Optional[str] = None
    points: List[ChartPoint] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str
    messages: List[ChatMessage] = Field(default_factory=list)


class QueryResponse(BaseModel):
    answer_text: str
    chart: Optional[ChartSpec] = None
    debug: Optional[dict[str, Any]] = None


class ColumnMeta(BaseModel):
    name: str
    dtype: str
    kind: str


class DatasetPreview(BaseModel):
    dataset_id: str
    columns: List[ColumnMeta]
    rows: List[dict[str, Any]]
    row_count: int

