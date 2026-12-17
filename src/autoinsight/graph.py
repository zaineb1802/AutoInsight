"""The LangGraph workflow.

Every reviewed stage is a producer node followed by a reviewer node. The reviewer writes
`next_stage`, and a conditional edge follows it: forward, back to an earlier stage, or
straight to the report when nothing usable is left. Nodes are generated from stages.STAGES.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from autoinsight.agents.actions import close_items
from autoinsight.agents.eda import EDAAgent
from autoinsight.agents.execution import (
    CleaningAgent,
    EvaluationAgent,
    FeatureAgent,
    FinalizeAgent,
    ModelingAgent,
    TuningAgent,
)
from autoinsight.agents.goal_parser import GoalParserAgent
from autoinsight.agents.report import ReportAgent
from autoinsight.agents.reviewers import review
from autoinsight.agents.strategy import StrategyAgent
from autoinsight.errors import InputValidationError
from autoinsight.stages import LABELS, ORDER, STAGES, next_stage
from autoinsight.state import AutoMLState
from autoinsight.workspace import Workspace

logger = logging.getLogger("autoinsight.graph")

PRODUCERS: dict[str, type] = {
    "goal_parser": GoalParserAgent,
    "eda": EDAAgent,
    "strategy": StrategyAgent,
    "cleaning": CleaningAgent,
    "feature": FeatureAgent,
    "modeling": ModelingAgent,
    "evaluation": EvaluationAgent,
    "tuning": TuningAgent,
    "finalize": FinalizeAgent,
    "report": ReportAgent,
}

# Failures here end the run: without a goal nothing can start, without a report nothing is delivered.
_FATAL = {"goal_parser", "report"}


def build_graph(ws: Workspace):
    """Compile the workflow for one run."""
    graph = StateGraph(AutoMLState)
    graph.add_edge(START, ORDER[0])
    for stage in STAGES:
        graph.add_node(stage.key, _producer(stage.key, stage.reviewed, ws))
        if stage.reviewed:
            reviewer = f"{stage.key}_review"
            graph.add_node(reviewer, _reviewer(stage.key, ws))
            graph.add_edge(stage.key, reviewer)
            targets = [*ORDER[: ORDER.index(stage.key) + 2], "report"]
            graph.add_conditional_edges(reviewer, lambda s: s["next_stage"], list(dict.fromkeys(targets)))
        else:
            graph.add_edge(stage.key, END if stage.key == ORDER[-1] else next_stage(stage.key))
    return graph.compile()


def recursion_limit(max_retries: int) -> int:
    """Upper bound on node visits: each retry re-runs at most the whole pipeline once."""
    nodes = len(STAGES) + sum(s.reviewed for s in STAGES)
    return nodes * (1 + len(STAGES) * max_retries) + 5


def _producer(stage: str, reviewed: bool, ws: Workspace) -> Callable[[AutoMLState], dict[str, Any]]:
    agent = PRODUCERS[stage]()

    def node(state: AutoMLState) -> dict[str, Any]:
        executions = {**state.get("executions", {})}
        executions[stage] = executions.get(stage, 0) + 1
        errors = {k: v for k, v in state.get("stage_errors", {}).items() if k != stage}
        attempt = executions[stage]
        logger.info("[STAGE] %s%s", LABELS[stage], f" (run {attempt})" if attempt > 1 else "")
        ws.emit("stage", stage=stage, status="running", attempt=attempt)
        try:
            update = agent.run(state, ws)
            status = "done"
        except InputValidationError:
            ws.emit("stage", stage=stage, status="failed", attempt=attempt)
            raise
        except Exception as exc:
            ws.emit("stage", stage=stage, status="failed", attempt=attempt)
            if stage in _FATAL:
                raise
            logger.exception("%s raised an error", LABELS[stage])
            errors[stage] = f"{type(exc).__name__}: {exc}"[:300]
            # Items were handed to this run even though it failed; mark them so they are not applied twice.
            update = {"work_items": close_items(state, stage)}
            if not reviewed:
                update["degradations"] = [f"{LABELS[stage]} failed: {errors[stage]}"]
            status = "failed"
        if status == "done":
            ws.emit("stage", stage=stage, status="done", attempt=attempt)
        return {**update, "executions": executions, "stage_errors": errors}

    return node


def _reviewer(stage: str, ws: Workspace) -> Callable[[AutoMLState], dict[str, Any]]:
    return lambda state: review(stage, state, ws)
