from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .datasets import registry
from .mock_llm import interpreter
from .models import DatasetHandle, DatasetPreview, QueryRequest, QueryResponse

app = FastAPI(title="Talking Rabbitt Backend", version="0.1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/datasets", response_model=DatasetHandle)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetHandle:
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        df = pd.read_csv(
            filepath_or_buffer=pd.io.common.BytesIO(content),
        )

        df.columns = [
            str(c).strip().replace(" ", "_").lower()
            for c in df.columns
        ]

        stored = registry.add(df)
        return DatasetHandle(dataset_id=stored.id)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - generic safety net
        raise HTTPException(status_code=500, detail=f"Failed to parse CSV: {exc}") from exc


@app.get("/datasets/{dataset_id}/preview", response_model=DatasetPreview)
def get_preview(dataset_id: str) -> DatasetPreview:
    try:
        preview = registry.get_preview(dataset_id)
        return preview
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found.")


@app.post("/datasets/{dataset_id}/query", response_model=QueryResponse)
def query_dataset(dataset_id: str, body: QueryRequest) -> QueryResponse:
    stored = registry.get(dataset_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = stored.df
    response = interpreter.answer_question(df, body.question, body.messages)
    return response


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc: Exception) -> JSONResponse:  # type: ignore[override]
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )


def create_app() -> FastAPI:
    return app

