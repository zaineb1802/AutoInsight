"""Shared LangGraph state.

The state holds decisions and summaries only. DataFrames and fitted models live in the
run's `Workspace`, so nothing in here can carry raw data into a prompt or an API response.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from autoinsight.schemas import (
    Attempt,
    DataProfile,
    EvaluationReport,
    FinalResult,
    ModelScore,
    Review,
    SplitPlan,
    Strategy,
    ThresholdPoint,
    WorkItem,
)


class AutoMLState(TypedDict, total=False):
    # Request
    goal: str
    requested_target: str | None
    keep_columns: list[str]  # columns the user vouches for; reviewers never exclude them

    requested_split: SplitPlan | None  # None lets the EDA reviewer choose
    miss_cost: float | None  # price of a missed positive, in false alarms

    # Goal parsing
    task_type: str
    target_column: str
    metric: str
    split: SplitPlan

    # Stage outputs
    profile: DataProfile
    insights: dict[str, list[str]]
    strategy: Strategy
    rival_strategy: Strategy | None  # the rule-based plan while the LLM's edits are unproven, or the reverse
    n_features: int
    leaderboard: list[ModelScore]
    model_failures: dict[str, str]
    evaluation: EvaluationReport
    selected: Attempt  # the attempt to export, after tuning
    threshold_curve: list[ThresholdPoint]
    final: FinalResult
    plots: list[str]
    report_path: str

    # Self-correction
    reviews: Annotated[list[Review], add]
    work_items: list[WorkItem]
    executions: dict[str, int]  # stage -> times run
    retries: dict[str, int]  # stage -> times sent back by a reviewer
    stage_errors: dict[str, str]  # stage -> exception message from its latest run
    attempts: list[Attempt]
    strategy_history: Annotated[list[str], add]  # readable log of plan changes
    degradations: Annotated[list[str], add]  # problems the run could not fix
    decisions: Annotated[list[str], add]  # what the deterministic steps did
    next_stage: str
