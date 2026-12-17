"""Compact description of a dataset. This is the only view of the data an LLM gets."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

ColumnType = Literal["numeric", "categorical", "boolean", "datetime", "text"]


class ColumnProfile(BaseModel):
    name: str
    type: ColumnType
    dtype: str
    missing_pct: float
    n_unique: int
    unique_ratio: float

    # Numeric summary, also used for datetimes as min/max strings
    stats: dict[str, Any] = {}
    skew: float | None = None
    outlier_pct: float = 0.0
    # Most frequent levels. Only filled for low-cardinality categoricals, never for
    # free text or identifiers, so row-level content stays out of prompts.
    top_values: dict[str, float] = {}
    # 0..1 strength of the univariate relationship with the target
    target_association: float | None = None
    # Set when the target is all but decided by whether this column is filled in, which happens
    # when a value is only recorded after the outcome
    filled_after_outcome: str | None = None

    # Flags
    numeric_as_text: bool = False
    id_like: bool = False
    constant: bool = False
    has_time: bool = False
    name_title: bool = False


class TargetProfile(BaseModel):
    name: str
    missing_pct: float
    n_unique: int
    is_numeric: bool
    is_float: bool = False
    skew: float | None = None
    min: float | None = None
    max: float | None = None
    # Classification view; empty when there are too many distinct values
    class_counts: dict[str, int] = {}

    @property
    def minority_ratio(self) -> float:
        total = sum(self.class_counts.values())
        return min(self.class_counts.values()) / total if total else 1.0


class DataProfile(BaseModel):
    n_rows: int
    n_cols: int
    n_rows_profiled: int
    duplicate_rows: int
    memory_mb: float
    columns: list[ColumnProfile]
    target: TargetProfile

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)

    def names(self, *types: str) -> list[str]:
        return [c.name for c in self.columns if not types or c.type in types]

    def for_llm(self, max_columns: int = 60) -> dict[str, Any]:
        """Token-bounded summary: the columns most related to the target come first."""
        ranked = sorted(self.columns, key=lambda c: -(c.target_association or 0))
        shown = ranked[:max_columns]
        return {
            "rows": self.n_rows,
            "columns": self.n_cols,
            "duplicate_rows": self.duplicate_rows,
            "target": self.target.model_dump(exclude_defaults=True),
            "features": [c.model_dump(exclude_defaults=True, exclude={"dtype"}) for c in shown],
            "features_omitted": len(ranked) - len(shown),
        }
