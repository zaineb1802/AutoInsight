"""Pipeline stages in execution order. Single source of truth for the graph, API and UI."""

from __future__ import annotations

from typing import NamedTuple


class Stage(NamedTuple):
    key: str
    label: str
    reviewed: bool


STAGES = [
    Stage("goal_parser", "Parsing goal", False),  # checked by the EDA reviewer
    Stage("eda", "Exploratory data analysis", True),
    Stage("strategy", "Planning strategy", True),
    Stage("cleaning", "Cleaning data", True),
    Stage("feature", "Engineering features", True),
    Stage("modeling", "Training models", True),
    Stage("evaluation", "Evaluating model", True),
    Stage("tuning", "Tuning best models", False),  # keeps a change only if fresh folds confirm it
    Stage("finalize", "Hold-out test and export", False),
    Stage("report", "Generating report", False),
]

ORDER = [s.key for s in STAGES]
LABELS = {s.key: s.label for s in STAGES}


def next_stage(key: str) -> str:
    return ORDER[ORDER.index(key) + 1]
