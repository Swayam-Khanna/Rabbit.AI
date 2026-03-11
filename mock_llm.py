from __future__ import annotations

import re
from typing import List

import pandas as pd

from . import analytics
from .models import ChatMessage, ChartPoint, ChartSpec, ChartType, QueryResponse


class MockLLMInterpreter:
    """
    A very small rule-based interpreter that simulates an LLM.

    It recognizes a handful of analytics-style questions and
    returns both natural-language answers and chart specs.
    """

    def __init__(self) -> None:
        self._top_keywords = ("which", "who", "top", "highest", "most")
        self._trend_keywords = ("trend", "over time", "by month", "monthly")

    def answer_question(
        self, df: pd.DataFrame, question: str, history: List[ChatMessage]
    ) -> QueryResponse:
        q_lower = question.lower()

        if any(k in q_lower for k in self._trend_keywords):
            return self._handle_trend(df, question)

        if any(k in q_lower for k in self._top_keywords):
            return self._handle_top(df, question)

        return self._handle_summary(df, question)

    def _handle_top(self, df: pd.DataFrame, question: str) -> QueryResponse:
        value_col = analytics.detect_numeric_column(df)
        cat_col = analytics.detect_category_column(df)
        if value_col is None or cat_col is None:
            return self._fallback_no_structure(df, question)

        top = analytics.top_by_category(df, cat_col, value_col, top_n=5)
        if top.empty:
            return self._fallback_no_structure(df, question)

        best_row = top.iloc[0]
        best_label = best_row[cat_col]
        best_value = float(best_row[value_col])

        answer = (
            f"Looking at `{value_col}` grouped by `{cat_col}`, "
            f"the highest value is **{best_value:,.2f}** for **{best_label}**."
        )

        points = [
            ChartPoint(x=str(row[cat_col]), y=float(row[value_col]))
            for _, row in top.iterrows()
        ]

        chart = ChartSpec(
            type=ChartType.BAR,
            x_field=str(cat_col),
            y_field=str(value_col),
            title=f"{value_col} by {cat_col} (top {len(points)})",
            points=points,
        )

        return QueryResponse(
            answer_text=answer,
            chart=chart,
            debug={"intent": "top_by_category", "value_col": value_col, "cat_col": cat_col},
        )

    def _handle_trend(self, df: pd.DataFrame, question: str) -> QueryResponse:
        value_col = analytics.detect_numeric_column(df)
        date_col = analytics.detect_date_column(df)
        if value_col is None or date_col is None:
            return self._fallback_no_structure(df, question)

        grouped, x_label = analytics.aggregate_by_month(df, date_col, value_col)
        if grouped.empty:
            return self._fallback_no_structure(df, question)

        points = [
            ChartPoint(x=row["month"], y=float(row[value_col]))
            for _, row in grouped.iterrows()
        ]

        answer = (
            f"I computed monthly totals of `{value_col}` using `{date_col}`. "
            f"The chart shows how {value_col} evolves by {x_label}."
        )

        chart = ChartSpec(
            type=ChartType.LINE,
            x_field=x_label,
            y_field=str(value_col),
            title=f"{value_col} trend by {x_label}",
            points=points,
        )

        return QueryResponse(
            answer_text=answer,
            chart=chart,
            debug={"intent": "trend_over_time", "value_col": value_col, "date_col": date_col},
        )

    def _handle_summary(self, df: pd.DataFrame, question: str) -> QueryResponse:
        value_col = analytics.detect_numeric_column(df)
        if value_col is None:
            answer = (
                "I could not find a clear numeric column to aggregate. "
                "Try asking about revenue, sales, or totals if your data has them."
            )
            return QueryResponse(answer_text=answer, chart=None, debug={"intent": "fallback"})

        total = float(df[value_col].sum())
        avg = float(df[value_col].mean())

        answer = (
            f"I summarized the `{value_col}` column.\n\n"
            f"- Total: **{total:,.2f}**\n"
            f"- Average per row: **{avg:,.2f}**\n\n"
            "You can also ask questions like:\n"
            "- Which region had the highest revenue?\n"
            "- Show revenue trend by month.\n"
            "- Which salesperson generated the most sales?"
        )

        return QueryResponse(
            answer_text=answer,
            chart=None,
            debug={"intent": "summary", "value_col": value_col},
        )

    def _fallback_no_structure(self, df: pd.DataFrame, question: str) -> QueryResponse:
        cols = ", ".join(f"`{c}`" for c in df.columns)
        answer = (
            "I wasn't able to confidently interpret that question against this dataset.\n\n"
            f"The dataset has these columns: {cols}.\n"
            "Try asking about highest values by region or salesperson, or trends over time."
        )
        return QueryResponse(answer_text=answer, chart=None, debug={"intent": "unrecognized"})


interpreter = MockLLMInterpreter()

