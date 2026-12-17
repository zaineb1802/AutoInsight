import pickle

import numpy as np
import pandas as pd
import pytest

from autoinsight import graph
from autoinsight.errors import InputValidationError
from autoinsight.pipeline import run
from autoinsight.tools.io import load_file

from .conftest import EXAMPLE

GOAL = "Predict which customers will churn"


def loops(state):
    return [(r.stage, r.next_stage) for r in state["reviews"] if r.verdict == "retry"]


def simple(n=150, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return pd.DataFrame(x, columns=["a", "b", "c"]).assign(label=np.where(x[:, 0] + rng.normal(0, 0.5, n) > 0, "up", "down"))


def test_example_corrects_metric_and_leakage(tmp_path):
    df = load_file(EXAMPLE)
    result = run(df, GOAL, tmp_path, llm="none")
    state = result.state
    assert loops(state) == [("eda", "goal_parser"), ("evaluation", "strategy")]
    assert state["metric"] == "f1_macro"
    assert "final_bill_adjustment" not in state["strategy"].features.inputs()
    assert [a.valid for a in state["attempts"]] == [False, True]
    assert state["final"].attempt_id == 2
    assert {w.status for w in state["work_items"]} == {"resolved"}

    model = pickle.loads(result.model_path.read_bytes())
    assert set(model.predict(df.drop(columns="churned").head(50))) <= {"yes", "no"}
    report = result.report_path.read_text(encoding="utf-8")
    assert "rejected: suspected leakage" in report


def test_keep_columns_overrules_the_leakage_reviewer(tmp_path, fast):
    result = run(load_file(EXAMPLE), GOAL, tmp_path, llm="none", settings=fast, keep_columns=["final_bill_adjustment"])
    assert "final_bill_adjustment" in result.state["strategy"].features.inputs()


def test_runs_are_reproducible(tmp_path, fast):
    first, second = (run(simple(), "predict label", tmp_path / str(i), llm="none", settings=fast).state for i in range(2))
    assert first["leaderboard"][0].score == second["leaderboard"][0].score
    assert first["final"].holdout == second["final"].holdout


def test_noise_stops_after_the_retry_budget_and_is_reported(tmp_path, fast):
    df = simple().assign(label=np.random.default_rng(1).choice(["x", "y"], 150))
    result = run(df, "predict label", tmp_path, llm="none", settings=fast)
    assert max(result.state["retries"].values()) <= fast.max_retries
    if result.state["degradations"]:
        assert "Unresolved problems" in result.report_path.read_text(encoding="utf-8")


def test_crashing_stage_degrades_instead_of_failing(tmp_path, fast, monkeypatch):
    class Broken:
        def run(self, state, ws):
            raise ValueError("boom")

    monkeypatch.setitem(graph.PRODUCERS, "modeling", Broken)
    result = run(simple(), "predict label", tmp_path, llm="none", settings=fast)
    assert result.state["executions"]["modeling"] == fast.max_retries + 1
    assert result.model_path is None
    assert "boom" in result.report_path.read_text(encoding="utf-8")


def test_llm_critic_sends_the_plan_back(tmp_path, fast, fake_llm):
    llm, model = fake_llm({"audit features": {"leaky_columns": {"b": {"reason": "recorded after the outcome", "certain": True}}}})
    state = run(simple(), "predict label", tmp_path, llm=llm, settings=fast).state
    assert ("strategy", "strategy") in loops(state)
    assert "b" not in state["strategy"].features.inputs()
    assert max(map(len, model.sent)) < 24_001


def test_second_reading_of_the_target_is_reported_and_metric_sets_the_task(tmp_path, fast):
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    total = (10 + 3 * x + rng.normal(size=300)).round()
    df = pd.DataFrame({"x": x, "noise": rng.normal(size=300), "motor_score": total + rng.normal(0, 1, 300),
                       "total_score": total.clip(4, 16)})
    state = run(df, "Predict total_score with r2", tmp_path, llm="none", settings=fast).state
    assert state["task_type"] == "regression"
    warned = [f.message for r in state["reviews"] for f in r.findings if f.code == "possible_leakage"]
    assert len(warned) == 1 and "motor_score" in warned[0]


def test_wrong_task_from_the_llm_is_corrected(tmp_path, fast, fake_llm):
    llm, _ = fake_llm({"map a user's": {"target_column": "c", "task_type": "classification", "metric": "accuracy"}})
    state = run(simple(), "predict c", tmp_path, llm=llm, settings=fast).state
    assert ("eda", "goal_parser") in loops(state)
    assert (state["task_type"], state["metric"]) == ("regression", "r2")


@pytest.mark.parametrize(("df", "kwargs", "message"), [
    (simple(), {"target": "lable"}, "Did you mean label"),
    (simple().head(10), {}, "at least 30"),
    (simple()[["a"]], {}, "target and at least one feature"),
    (simple().assign(label="same"), {}, "single value"),
    (simple().assign(label=lambda d: d.label.where(d.index < 40)), {}, "missing"),
])
def test_invalid_input_is_explained(tmp_path, df, kwargs, message):
    with pytest.raises(InputValidationError, match=message):
        run(df, "predict label", tmp_path, llm="none", **kwargs)
