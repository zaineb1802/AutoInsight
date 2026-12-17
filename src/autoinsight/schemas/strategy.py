"""The plan that drives every deterministic step. Agents and reviewers only edit this."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

Encoding = Literal["onehot", "ordinal", "target"]


class SplitPlan(BaseModel):
    """How rows are divided for cross-validation and the hold-out."""

    kind: Literal["random", "time", "group"] = "random"
    column: str | None = None  # date column for "time", entity column for "group"


class CleaningPlan(BaseModel):
    drop_columns: dict[str, str] = {}  # column -> reason
    to_numeric: list[str] = []
    drop_duplicates: bool = True
    min_class_count: int = 0  # rows of classes rarer than this are dropped
    impute_numeric: Literal["median", "mean"] = "median"
    missing_indicators: bool = True
    clip_outliers: list[str] = []


class FeaturePlan(BaseModel):
    numeric: list[str] = []
    categorical: dict[str, Encoding] = {}
    boolean: list[str] = []
    datetime: list[str] = []
    text: list[str] = []
    name_title: list[str] = []  # "Surname, Title. First" columns -> title category
    log_transform: list[str] = []
    interactions: list[str] = []  # pairwise products of these
    polynomials: list[str] = []  # squares of these
    max_categories: int = 20
    tfidf_max_features: int = 100

    def inputs(self) -> list[str]:
        return [*self.numeric, *self.categorical, *self.boolean, *self.datetime, *self.text, *self.name_title]

    def remove(self, column: str) -> None:
        self.categorical.pop(column, None)
        for name in ("numeric", "boolean", "datetime", "text", "name_title",
                     "log_transform", "interactions", "polynomials"):
            setattr(self, name, [c for c in getattr(self, name) if c != column])


class ModelPlan(BaseModel):
    candidates: list[str] = []
    balance_classes: bool = False
    regularized: bool = False
    log_target: bool = False
    params: dict[str, dict[str, Any]] = {}  # model name -> tuned hyperparameters
    # Two-class problems: predict `positive` when its probability reaches the threshold
    threshold: float | None = None
    positive: int | str | None = None


class Strategy(BaseModel):
    source: Literal["rules", "llm"] = "rules"  # "llm" when the LLM edited the rule-based plan
    cleaning: CleaningPlan = CleaningPlan()
    features: FeaturePlan = FeaturePlan()
    modeling: ModelPlan = ModelPlan()
    split: SplitPlan = SplitPlan()
    rationale: str = ""

    def exclude(self, column: str, reason: str) -> None:
        self.cleaning.drop_columns[column] = reason
        self.cleaning.to_numeric = [c for c in self.cleaning.to_numeric if c != column]
        self.cleaning.clip_outliers = [c for c in self.cleaning.clip_outliers if c != column]
        self.features.remove(column)
