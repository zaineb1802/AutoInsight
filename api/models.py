"""Request and response models of the API."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from autoinsight.schemas import ModelScore, SplitPlan, ThresholdPoint


class DataSource(StrEnum):
    FILE = "file"
    URL = "url"
    GSHEET = "gsheet"


class LLMBackend(StrEnum):
    AUTO = "auto"
    GROQ = "groq"
    GEMINI = "gemini"
    NONE = "none"


class RunConfig(BaseModel):
    """Payload of POST /api/run."""

    goal: str = Field(min_length=5, description="Objective in plain English")
    llm: LLMBackend = LLMBackend.AUTO
    source_type: DataSource
    file_path: str | None = Field(None, description="`path` returned by /api/upload")
    url: str | None = None
    gsheet_url: str | None = None
    target: str | None = Field(None, description="Target column; inferred from the goal when empty")
    keep_columns: list[str] = Field([], description="Columns that must never be dropped as leakage or noise")
    split: Literal["auto", "random", "time", "group"] = Field("auto", description="How test rows are held out")
    split_column: str | None = Field(None, description="Date or entity column for a time or group split")
    miss_cost: float | None = Field(None, gt=0, description="Price of a missed positive, in false alarms")
    ask: bool = Field(False, description="Pause and ask before dropping a column suspected of leakage")


class SuspectColumn(BaseModel):
    name: str
    reason: str
    drop: bool  # what happens if nobody answers


class Question(BaseModel):
    """The run is paused until POST /api/jobs/{id}/answer, or until the deadline."""

    columns: list[SuspectColumn]
    deadline: float


class Answer(BaseModel):
    keep: list[str] = Field(description="Columns that will be known when predicting")


class ExplainRequest(BaseModel):
    row: dict[str, Any]
    threshold: float | None = Field(None, gt=0, lt=1)


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    goal: str
    created_at: float
    finished_at: float | None = None
    elapsed_seconds: float | None = None

    current_stage: str | None = None  # label of the running stage
    stages_done: list[str] = []
    retries: int = 0  # times a reviewer sent work back
    question: Question | None = None  # set while the run waits for the user

    task_type: str | None = None
    target_column: str | None = None
    metric: str | None = None
    split: SplitPlan = SplitPlan()
    model_results: list[ModelScore] = []  # cross-validation
    best_model: str | None = None
    best_score: float | None = None  # hold-out
    best_r2: float | None = None
    cv_score: float | None = None
    holdout: dict[str, float] = {}
    baseline_score: float | None = None  # hold-out score of guessing the most common or average value
    confusion: dict[str, dict[str, int]] = {}  # actual class -> predicted class -> rows
    positive: int | str | None = None  # two-class targets: the class the threshold applies to
    threshold: float | None = None
    threshold_curve: list[ThresholdPoint] = []
    miss_cost: float | None = None
    cost: float | None = None  # per hold-out row, when miss_cost is set
    baseline_cost: float | None = None
    n_train: int | None = None
    n_holdout: int | None = None
    feature_importance: dict[str, float] = {}
    plots: list[str] = []
    problems: list[str] = []  # what the run could not fix

    error: str | None = None
    logs: list[str] = []
    timeline: list[dict[str, Any]] = []  # stage, review and loop events in order
