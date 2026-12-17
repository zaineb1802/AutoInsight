"""Reviewer output: findings, verdicts, and the work items they turn into."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

Severity = Literal["info", "warning", "error", "critical"]

# What a reviewer may ask a producer to do. Implemented in agents/actions.py.
Action = Literal[
    "retry",
    "set_task",
    "set_metric",
    "set_split",
    "full_profile",
    "exclude_columns",
    "reset_strategy",
    "drop_rare_classes",
    "keep_duplicates",
    "enrich_features",
    "reduce_features",
    "expand_candidates",
    "regularize",
    "balance_classes",
]


class Finding(BaseModel):
    """One problem. `error` and `critical` block progress and need a `route_to`."""

    code: str
    severity: Severity
    message: str
    route_to: str | None = None
    action: Action = "retry"
    params: dict[str, Any] = {}

    @property
    def blocking(self) -> bool:
        return self.severity in ("error", "critical")


class Review(BaseModel):
    stage: str
    attempt: int
    verdict: Literal["pass", "retry", "degraded"]
    findings: list[Finding] = []
    next_stage: str


class WorkItem(BaseModel):
    id: int
    code: str
    raised_by: str  # stage whose reviewer raised it
    stage: str  # stage that must fix it
    action: Action
    params: dict[str, Any] = {}
    message: str
    status: Literal["open", "applied", "resolved", "unresolved", "abandoned"] = "open"
