"""Splits, tuning, thresholds, questions to the user, and using an exported model."""

import numpy as np
import pandas as pd
import pytest

from autoinsight.errors import InputValidationError
from autoinsight.pipeline import run
from autoinsight.schemas import ModelPlan, SplitPlan, Strategy
from autoinsight.tasks import SEARCH, TASKS
from autoinsight.tools import modeling
from autoinsight.tools.inference import Predictor

from .test_pipeline import loops, simple


def visits(entities=40, seed=0):
    """Several visits per patient; the outcome belongs to the patient, not to the visit."""
    rng = np.random.default_rng(seed)
    patient = np.repeat(np.arange(entities), 6)
    age = rng.normal(50, 10, entities)[patient].round(3)
    sick = np.where(rng.random(entities) > 0.5, "yes", "no")[patient]
    return pd.DataFrame({"patient_id": patient, "age": age, "pulse": rng.normal(70, 8, len(patient)), "sick": sick})


def daily(n=240, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({"date": pd.date_range("2023-01-01", periods=n).astype(str), "x": x, "noise": rng.normal(size=n),
                         "sales": 3 * x + rng.normal(size=n)}).sample(frac=1, random_state=seed)


def test_repeated_entities_are_not_split_across_train_and_test(tmp_path, fast):
    state = run(visits(), "Predict sick patients", tmp_path, llm="none", settings=fast, target="sick").state
    assert ("eda", "goal_parser") in loops(state)
    assert state["split"] == SplitPlan(kind="group", column="patient_id")
    assert "patient_id" not in state["strategy"].features.inputs()
    # The outcome is random per patient. A random split would look nearly perfect here.
    assert state["attempts"][0].cv_score < 0.8


def test_group_folds_share_no_entity():
    df = modeling.add_split_key(visits(), SplitPlan(kind="group", column="patient_id"))
    plan = SplitPlan(kind="group", column="patient_id")
    folds = modeling.make_folds(df, df["sick"], "classification", plan, 4, 0)
    assert len(folds) == 4
    assert all(not set(df.patient_id.iloc[a]) & set(df.patient_id.iloc[b]) for a, b in folds)


def test_forecast_goal_holds_out_the_latest_rows(tmp_path, fast):
    captured = {}
    original = modeling.finalize

    def spy(train, holdout, *args, **kwargs):
        captured.update(train=train["date"].max(), holdout=holdout["date"].min())
        return original(train, holdout, *args, **kwargs)

    modeling.finalize = spy
    try:
        state = run(daily(), "Forecast sales for next month", tmp_path, llm="none", settings=fast).state
    finally:
        modeling.finalize = original
    assert state["split"].kind == "time"
    assert captured["train"] < captured["holdout"]


def test_user_split_choice_is_respected(tmp_path, fast):
    state = run(visits(), "Predict sick", tmp_path, llm="none", settings=fast, split=SplitPlan()).state
    assert state["split"].kind == "random"
    with pytest.raises(InputValidationError, match="not in the dataset"):
        run(visits(), "Predict sick", tmp_path, llm="none", split=SplitPlan(kind="time", column="nope"))


@pytest.mark.parametrize(("task", "name"), [(t, m) for t, task in TASKS.items() for m in task.models if m in SEARCH])
def test_every_search_space_fits_its_model(task, name):
    import optuna

    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
    plan = Strategy(modeling=ModelPlan(params={name: SEARCH[name](trial)}))
    X = np.random.default_rng(0).normal(size=(80, 3))
    y = X[:, 0] if task == "regression" else (X[:, 0] > 0).astype(int)
    assert len(modeling.build_model(plan, task, name, 0).fit(X, y).predict(X)) == 80


def test_a_high_miss_cost_lowers_the_threshold(tmp_path, fast):
    df = simple(400).assign(label=lambda d: np.where(d.a + d.b > 1.8, "yes", "no"))
    df.loc[::9, "label"] = "yes"  # some positives no feature explains
    cheap, dear = (run(df, "predict label", tmp_path / str(c), llm="none", settings=fast, miss_cost=c).state["final"]
                   for c in (0.5, 20))
    assert dear.positive == "yes"
    assert dear.threshold < cheap.threshold
    assert dear.confusion["yes"]["no"] <= cheap.confusion["yes"]["no"]
    assert dear.cost is not None and len(dear.threshold_curve) > 10


def test_answers_decide_what_happens_to_suspicious_columns(tmp_path, fast, fake_llm):
    critic = {"audit features": {"leaky_columns": {
        "b": {"reason": "set afterwards", "certain": True}, "c": {"reason": "perhaps late", "certain": False}}}}
    asked = []

    def keep_b(columns, default_drops):
        asked.append((set(columns), default_drops))
        return ["b"]

    state = run(simple(), "predict label", tmp_path, llm=fake_llm(critic)[0], settings=fast, ask=keep_b).state
    assert asked == [({"b", "c"}, ["b"])]
    assert "b" in state["strategy"].features.inputs() and "c" not in state["strategy"].features.inputs()

    # Nobody answers: the certain one goes, the doubtful one is reported and stays.
    state = run(simple(), "predict label", tmp_path, llm=fake_llm(critic)[0], settings=fast, ask=lambda *_: None).state
    assert "b" not in state["strategy"].features.inputs() and "c" in state["strategy"].features.inputs()
    assert any(f.code == "possible_leakage" for r in state["reviews"] for f in r.findings)


def test_llm_plan_has_to_beat_the_rule_based_one(tmp_path, fast, fake_llm):
    llm, _ = fake_llm({"improving a data": {"candidates": ["ExtraTreesClassifier", "HistGradientBoostingClassifier"]}})
    state = run(simple(), "predict label", tmp_path, llm=llm, settings=fast).state
    note = next(n for n in state["strategy_history"] if "Kept the" in n)
    winner = state["attempts"][0]
    assert ("rule-based plan:" in note) == (winner.strategy.source == "rules")
    best, other = (float(x) for x in (note.split("accuracy ")[1].split()[0], note.split("against ")[1].split()[0]))
    assert best >= other


def test_exported_model_predicts_and_explains(tmp_path, fast):
    df = simple(300)
    result = run(df, "predict label", tmp_path, llm="none", settings=fast)
    predictor = Predictor(result.model_path)
    out = predictor.predict(df.drop(columns="label"))
    assert len(out) == 300 and set(out["prediction"]) == {"up", "down"}
    assert out["probability"].between(0, 1).all()

    row = df.drop(columns="label").loc[df["a"].idxmax()].to_dict()
    why = predictor.explain(row)
    assert why["prediction"] == "up"
    assert why["contributions"][0]["column"] == "a" and why["contributions"][0]["effect"] > 0
    assert sum(c["effect"] for c in why["contributions"]) == pytest.approx(why["value"] - why["average"])

    with pytest.raises(InputValidationError, match="missing: a"):
        predictor.predict(df[["b", "c"]])
    assert {d["name"] for d in predictor.describe_inputs()} == {"a", "b", "c"}
