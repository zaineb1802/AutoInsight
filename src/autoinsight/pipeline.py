"""Entry point shared by the CLI and the API: validate the input, then run the graph."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from autoinsight.config import Settings
from autoinsight.errors import InputValidationError
from autoinsight.graph import build_graph, recursion_limit
from autoinsight.llm import LLMClient, get_llm
from autoinsight.schemas import SplitPlan
from autoinsight.state import AutoMLState
from autoinsight.tools.preprocessing import normalize_frame
from autoinsight.workspace import Ask, EventSink, Workspace

logger = logging.getLogger("autoinsight.pipeline")


@dataclass
class RunResult:
    state: AutoMLState
    output_dir: Path
    report_path: Path
    model_path: Path | None  # None when the run degraded before exporting a model


def validate_input(df: pd.DataFrame, settings: Settings) -> None:
    """Reject data no pipeline could use, before any agent runs."""
    if df.shape[1] < 2:
        raise InputValidationError(
            f"The dataset has {df.shape[1]} column(s); a target and at least one feature are needed. "
            "Check the file's delimiter.")
    if len(df) < settings.min_rows:
        raise InputValidationError(f"The dataset has {len(df)} rows; at least {settings.min_rows} are needed.")
    missing = float(df.isna().to_numpy().mean())
    if missing > settings.max_overall_missing:
        raise InputValidationError(
            f"{missing:.0%} of all cells are missing (limit {settings.max_overall_missing:.0%}).")


def run(
    df: pd.DataFrame,
    goal: str,
    output_dir: Path,
    *,
    report_path: Path | None = None,
    llm: str | LLMClient = "auto",
    target: str | None = None,
    keep_columns: list[str] | None = None,
    split: SplitPlan | None = None,
    miss_cost: float | None = None,
    settings: Settings | None = None,
    on_event: EventSink | None = None,
    ask: Ask | None = None,
) -> RunResult:
    """Run the full workflow. Raises InputValidationError when the request itself is unusable.

    `split` overrides how rows are held out; None picks one from the goal and the data.
    `miss_cost` is the price of a missed positive in false alarms, for two-class targets.
    `ask` is called when reviewers suspect columns of leakage; see `workspace.Ask`.
    """
    settings = settings or Settings()
    df = normalize_frame(df)
    logger.info("Dataset: %d rows × %d columns", *df.shape)
    validate_input(df, settings)
    if unknown := [c for c in keep_columns or [] if c not in df.columns]:
        raise InputValidationError(f"Columns to keep are not in the dataset: {', '.join(unknown)}")
    if split and split.kind != "random" and split.column not in df.columns:
        raise InputValidationError(f"The {split.kind} column '{split.column}' is not in the dataset.")
    if miss_cost is not None and miss_cost <= 0:
        raise InputValidationError("The cost of a missed positive must be above 0.")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_path or output_dir / "report.md"
    ws = Workspace(
        raw=df,
        llm=llm if isinstance(llm, LLMClient) else get_llm(llm),
        output_dir=output_dir,
        report_path=report_path,
        settings=settings,
        on_event=on_event or (lambda event: None),
        ask=ask,
    )
    initial: AutoMLState = {"goal": goal, "requested_target": target, "keep_columns": keep_columns or [],
                            "requested_split": split, "miss_cost": miss_cost}
    state = build_graph(ws).invoke(initial, {"recursion_limit": recursion_limit(settings.max_retries)})
    model_path = output_dir / "model.pkl"
    return RunResult(state, output_dir, report_path, model_path if model_path.exists() else None)
