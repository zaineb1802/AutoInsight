"""What each reviewer action does to the Strategy.

Reviewers name an action; producers call `apply_open_items` at the start of their stage to
carry it out. `set_task`, `set_metric` and `full_profile` change no strategy and are read
directly by the goal parser and the EDA agent.
"""

from __future__ import annotations

from autoinsight.schemas import DataProfile, Strategy, WorkItem
from autoinsight.state import AutoMLState
from autoinsight.tasks import TASKS


def open_items(state: AutoMLState, stage: str) -> list[WorkItem]:
    return [w for w in state.get("work_items", []) if w.stage == stage and w.status == "open"]


def close_items(state: AutoMLState, stage: str) -> list[WorkItem]:
    """Copy of all work items with this stage's open ones marked as applied."""
    return [
        w.model_copy(update={"status": "applied"}) if w.stage == stage and w.status == "open" else w
        for w in state.get("work_items", [])
    ]


def apply_open_items(state: AutoMLState, stage: str) -> tuple[Strategy, list[str]]:
    """Patch a copy of the current strategy with this stage's open work items."""
    strategy = state["strategy"].model_copy(deep=True)
    notes = [note for item in open_items(state, stage) if (note := _apply(item, strategy, state))]
    return strategy, [f"[{stage}] {n}" for n in notes]


def _apply(item: WorkItem, strategy: Strategy, state: AutoMLState) -> str:
    features, cleaning, modeling = strategy.features, strategy.cleaning, strategy.modeling
    match item.action:
        case "exclude_columns":
            columns = item.params["columns"]
            for col in columns:
                strategy.exclude(col, item.params.get("reason", item.code))
            return f"Excluded {', '.join(columns)}: {item.params.get('reason', item.code)}"
        case "drop_rare_classes":
            cleaning.min_class_count = item.params["min_count"]
            return f"Drop classes with fewer than {cleaning.min_class_count} rows"
        case "keep_duplicates":
            cleaning.drop_duplicates = False
            return "Keep duplicate rows"
        case "enrich_features":
            top = strongest_numeric(state["profile"], features.numeric)
            features.interactions, features.polynomials = top[:4], top[:3]
            features.tfidf_max_features = 300
            features.max_categories = 40
            return f"Added interactions and squares of {', '.join(top[:4]) or 'no columns'}; larger text and category vocabularies"
        case "reduce_features":
            return _reduce(strategy)
        case "expand_candidates":
            extra = [m for m in TASKS[state["task_type"]].extra if m not in modeling.candidates]
            modeling.candidates = [*modeling.candidates, *extra]
            return f"Added model families: {', '.join(extra) or 'none left'}"
        case "regularize":
            modeling.regularized = True
            return "Switched candidates to their regularized settings"
        case "balance_classes":
            balance(strategy)
            return "Weighted classes inversely to their frequency"
    return ""  # "retry" and "reset_strategy" need no patch


def balance(strategy: Strategy) -> None:
    """Class weighting. Exact gradient boosting has no support for it, so use the histogram version."""
    strategy.modeling.balance_classes = True
    strategy.modeling.candidates = list(dict.fromkeys(
        "HistGradientBoostingClassifier" if m == "GradientBoostingClassifier" else m
        for m in strategy.modeling.candidates
    ))


def strongest_numeric(profile: DataProfile, columns: list[str]) -> list[str]:
    strength = {c.name: c.target_association or 0.0 for c in profile.columns}
    return sorted(columns, key=lambda c: (-strength.get(c, 0.0), c))


def _reduce(strategy: Strategy) -> str:
    """Shrink the encoded width. Each call is stronger than the last."""
    features = strategy.features
    features.interactions, features.polynomials = [], []
    features.max_categories = max(4, features.max_categories // 3)
    if features.tfidf_max_features > 20:
        features.tfidf_max_features = max(10, features.tfidf_max_features // 5)
        return (f"Capped text features at {features.tfidf_max_features} per column "
                f"and categories at {features.max_categories}")
    dropped = list(features.text)
    features.text = []
    features.categorical = dict.fromkeys(features.categorical, "target")
    return f"Dropped text columns ({', '.join(dropped) or 'none'}) and target-encoded all categories"
