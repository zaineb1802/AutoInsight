import numpy as np
import pandas as pd
import pytest

from autoinsight.agents.goal_parser import guess_target, infer_task, named_metric
from autoinsight.agents.strategy import apply_edits, baseline_strategy
from autoinsight.errors import InputValidationError
from autoinsight.tools.features import build_preprocessor
from autoinsight.tools.io import load_file
from autoinsight.tools.preprocessing import normalize_frame, to_numeric
from autoinsight.tools.profiling import profile_dataframe, profile_target

from .conftest import EXAMPLE


@pytest.fixture(scope="module")
def churn():
    return normalize_frame(load_file(EXAMPLE))


def test_column_types_are_detected(churn):
    profile = profile_dataframe(churn, "churned", "classification")
    types = {c.name: c.type for c in profile.columns}
    assert types["signup_date"] == "datetime"
    assert types["contract"] == "categorical"
    assert types["paperless_billing"] == "boolean"
    assert types["last_note"] == "text"
    assert types["lifetime_value"] == "numeric"
    assert profile.column("lifetime_value").numeric_as_text
    assert profile.column("customer_id").id_like
    assert profile.column("currency").constant


def test_profile_for_llm_has_no_row_level_content(churn):
    summary = str(profile_dataframe(churn, "churned", "classification").for_llm())
    assert not any(note in summary for note in churn["last_note"].dropna())
    assert not any(cid in summary for cid in churn["customer_id"])


def test_numbers_in_text_and_missing_markers():
    df = normalize_frame(pd.DataFrame({"x": ["$1,200.50", "?", "45%", " N/A "]}))
    assert to_numeric(df["x"]).tolist()[::2] == [1200.5, 45.0]
    assert df["x"].isna().sum() == 2


def test_preprocessor_handles_unseen_and_missing_values(churn):
    strategy = baseline_strategy(profile_dataframe(churn, "churned", "classification"), "classification", [])
    pipe = build_preprocessor(strategy, "classification", 2, 0).fit(churn, churn["churned"])
    row = churn.head(1).copy()
    row["contract"], row["monthly_charge"], row["signup_date"], row["last_note"] = "weekly", np.nan, None, None
    assert np.isfinite(pipe.transform(row)).all()


@pytest.mark.parametrize(("goal", "columns", "expected"), [
    ("Predict which customers will churn", ["customer_id", "age", "churned"], "churned"),
    ("Predict house prices based on area", ["area", "sale_price"], "sale_price"),
    ("Predict passenger survival", ["PassengerId", "Survived", "Age"], "Survived"),
    ("Predict the hourly count of rented bikes", ["hour", "temp", "count"], "count"),
    ("Do something useful", ["a", "target", "b"], "target"),
    ("Do something useful", ["a", "b"], None),
])
def test_target_guess(goal, columns, expected):
    assert guess_target(goal, pd.DataFrame(columns=columns)) == expected


def test_task_and_metric_inference():
    assert infer_task(profile_target(pd.Series([1.5, 2.5, 3.1], name="y"))) == "regression"
    assert infer_task(profile_target(pd.Series([0, 1, 1], name="y"))) == "classification"
    assert named_metric("maximise balanced accuracy") == "balanced_accuracy"


def test_column_filled_in_after_the_outcome_is_flagged():
    survived = pd.Series([0, 1] * 100)
    df = pd.DataFrame({"boat": np.where(survived == 1, "A", None), "cabin": ["C1", "C2", None, None] * 50,
                       "survived": survived})
    flagged = {c.name: c.filled_after_outcome for c in profile_dataframe(df, "survived", "classification").columns}
    assert flagged["boat"] and not flagged["cabin"]


def test_llm_edits_outside_the_vocabulary_are_ignored(churn):
    profile = profile_dataframe(churn, "churned", "classification")
    strategy = baseline_strategy(profile, "classification", ["region"])
    before = strategy.model_copy(deep=True)
    apply_edits(strategy, {
        "drop_columns": {"region": "not its decision"},
        "encodings": {"contract": "magic", "no_such_column": "onehot"},
        "candidates": ["DeepNet9000"],
        "log_transform": "all",
    }, profile, "classification")
    assert strategy == before


@pytest.mark.parametrize(("name", "content", "message"), [
    ("a.txt", "x", "Unsupported file type"), ("a.csv", "", "is empty"), ("a.json", "{oops", "Could not read"),
])
def test_bad_files_give_clear_errors(tmp_path, name, content, message):
    (tmp_path / name).write_text(content)
    with pytest.raises(InputValidationError, match=message):
        load_file(tmp_path / name)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx", ".json", ".parquet"])
def test_every_file_format_loads(tmp_path, suffix):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    path = tmp_path / f"d{suffix}"
    writer = {".csv": df.to_csv, ".xlsx": df.to_excel, ".parquet": df.to_parquet}.get(suffix)
    writer(path, index=False) if writer else df.to_json(path, orient="records")
    assert load_file(path).to_dict("list") == {"a": [1, 2], "b": ["x", "y"]}
