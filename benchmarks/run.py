"""Benchmark AutoInsight on public datasets (downloaded from OpenML; most are also on Kaggle).

    python benchmarks/run.py                       # every dataset, three seeds, no LLM
    python benchmarks/run.py --modes llm --seeds 0 # add the LLM runs (needs an API key)
    python benchmarks/run.py --summary             # print the tables from results.csv

A quarter of each dataset is set aside here, before AutoInsight sees anything, and scored with
the exported model. Columns that would not be known when predicting are blanked in those rows,
so a model that leans on them pays for it, as it would in real use.

Modes: `lightgbm` is LightGBM with default settings on the raw columns, as an outside reference.
`unreviewed` is AutoInsight with every reviewer switched off, `rules` has the reviewers on, and
`llm` also lets the LLM take part.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from autoinsight.config import Settings
from autoinsight.pipeline import run
from autoinsight.tools.inference import Predictor

RESULTS = Path(__file__).parent / "results.csv"
CACHE = Path("data/benchmark")
MODES = ("lightgbm", "unreviewed", "rules", "llm")
MAX_ROWS = 4_000
FIELDS = ["dataset", "seed", "mode", "task", "score", "macro_f1", "claimed", "leaks_used", "leaks", "retries",
          "problems", "model", "tuned", "plan", "split", "seconds"]


@dataclass
class Dataset:
    name: str
    openml_id: int
    goal: str
    target: str
    leaks: list[str] = field(default_factory=list)  # not known when predicting
    group: str | None = None  # rows of one entity must not be on both sides
    columns: list[str] | None = None  # proper names where OpenML has placeholders


DATASETS = [
    Dataset("titanic", 40945, "Predict which passengers survived", "survived", leaks=["boat", "body"]),
    Dataset("bank_marketing", 1461, "Predict which clients will subscribe to a term deposit before calling them", "subscribed",
            leaks=["call_duration"],
            columns=["age", "job", "marital", "education", "has_default", "balance", "housing_loan", "personal_loan",
                     "contact_type", "day", "month", "call_duration", "contacts_this_campaign",
                     "days_since_last_campaign", "previous_contacts", "previous_outcome", "subscribed"]),
    Dataset("telco_churn", 42178, "Predict customer churn", "Churn"),
    Dataset("credit_g", 31, "Predict the credit risk class of an applicant", "class"),
    Dataset("diabetes", 37, "Predict the diabetes test class", "class"),
    Dataset("adult_income", 1590, "Predict the income class of a person", "class"),
    Dataset("software_defects", 1067, "Predict which modules have defects", "defects"),
    Dataset("parkinsons", 4531, "Predict total_UPDRS of a new patient from voice measurements", "total_UPDRS",
            leaks=["motor_UPDRS"], group="subject_id",
            columns=["subject_id", "age", "sex", "test_time", "motor_UPDRS", "total_UPDRS", "jitter", "jitter_abs",
                     "jitter_rap", "jitter_ppq5", "jitter_ddp", "shimmer", "shimmer_db", "shimmer_apq3", "shimmer_apq5",
                     "shimmer_apq11", "shimmer_dda", "nhr", "hnr", "rpde", "dfa", "ppe"]),
    Dataset("house_prices", 42165, "Predict the SalePrice of a house", "SalePrice"),
    Dataset("wine_quality", 287, "Predict wine quality with r2", "quality"),
    Dataset("bike_sharing", 42712, "Predict the hourly count of rented bikes", "count"),
    Dataset("diamonds", 42225, "Predict the price of a diamond", "price"),
    Dataset("insurance", 43463, "Predict medical insurance charges", "charges"),
]


def load(d: Dataset) -> pd.DataFrame:
    df = fetch_openml(data_id=d.openml_id, as_frame=True, parser="auto", data_home=CACHE).frame
    if d.columns:
        df.columns = d.columns
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object)
    return df


def split(d: Dataset, df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if d.group:
        train, test = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(df, groups=df[d.group]))
        train, test = df.iloc[train], df.iloc[test]
    else:
        few = df[d.target].nunique() <= 10
        train, test = train_test_split(df, test_size=0.25, random_state=seed, stratify=df[d.target] if few else None)
    if len(train) > MAX_ROWS:
        train = train.sample(MAX_ROWS, random_state=seed)
    test = test.copy()
    test[d.leaks] = np.nan
    return train.reset_index(drop=True), test.reset_index(drop=True)


def evaluate(classify: bool, y: pd.Series, predicted: np.ndarray, chance: np.ndarray | None, classes: list) -> dict:
    if not classify:
        return {"score": r2_score(y, predicted)}
    y = y.astype(str)
    return {"score": roc_auc_score(y == str(classes[1]), chance[:, 1]),
            "macro_f1": f1_score(y, pd.Series(predicted).astype(str), average="macro")}


def reference(d: Dataset, train: pd.DataFrame, test: pd.DataFrame, classify: bool, seed: int) -> dict:
    """What a data scientist gets from one line of LightGBM, told nothing about leaks."""
    both = pd.concat([train, test]).drop(columns=d.target)
    for c in both.columns:
        if not pd.api.types.is_numeric_dtype(both[c]):
            both[c] = both[c].astype(str).where(both[c].notna()).astype("category")
    X, X_test = both.iloc[: len(train)], both.iloc[len(train):]
    y = train[d.target].astype(str) if classify else train[d.target]
    model = (LGBMClassifier if classify else LGBMRegressor)(random_state=seed, verbose=-1).fit(X, y)
    chance = model.predict_proba(X_test) if classify else None
    return {**evaluate(classify, test[d.target], model.predict(X_test), chance, list(getattr(model, "classes_", []))),
            "model": "LightGBM", "leaks_used": len(d.leaks)}


def autoinsight(d: Dataset, train: pd.DataFrame, test: pd.DataFrame, classify: bool, seed: int, mode: str) -> dict:
    settings = Settings(seed=seed, review=mode != "unreviewed")
    with tempfile.TemporaryDirectory() as folder:
        result = run(train, d.goal, Path(folder), llm="auto" if mode == "llm" else "none", settings=settings)
        state, final = result.state, result.state.get("final")
        row = {"retries": sum(r.verdict == "retry" for r in state["reviews"]),
               "problems": len(set(state.get("degradations", [])))}
        if final is None or state["target_column"] != d.target:
            return {**row, "model": "none" if final is None else f"wrong target: {state['target_column']}"}
        predictor = Predictor(result.model_path)
        features = test.drop(columns=d.target)
        predicted = predictor.predict(features).iloc[:, len(features.columns)].to_numpy()
        chance = predictor.model.predict_proba(features) if classify else None
        best = next(m for m in state["leaderboard"] if m.model_name == final.model_name)
        # What AutoInsight itself says to expect, on the same scale as `score`
        claimed = final.holdout.get("roc_auc" if classify else "r2")
        return {**row, **evaluate(classify, test[d.target], predicted, chance, predictor.classes),
                "claimed": claimed, "leaks_used": len(set(d.leaks) & set(predictor.inputs)), "model": final.model_name,
                "tuned": best.untuned_score is not None, "plan": state["strategy"].source, "split": state["split"].kind}


def existing() -> pd.DataFrame:
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=FIELDS)


def benchmark(names: list[str], modes: list[str], seeds: list[int]) -> None:
    done = {(r.dataset, r.seed, r.mode) for r in existing().itertuples()}
    for d in DATASETS:
        if names and d.name not in names:
            continue
        df = load(d)
        classify = df[d.target].nunique() == 2
        for seed in seeds:
            train, test = split(d, df, seed)
            for mode in modes:
                if (d.name, seed, mode) in done:
                    continue
                started = time.perf_counter()
                row = reference(d, train, test, classify, seed) if mode == "lightgbm" else \
                    autoinsight(d, train, test, classify, seed, mode)
                row |= {"dataset": d.name, "seed": seed, "mode": mode, "leaks": len(d.leaks),
                        "task": "classification" if classify else "regression",
                        "seconds": round(time.perf_counter() - started)}
                row = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
                new = not RESULTS.exists()
                with RESULTS.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, FIELDS)
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
                print({k: row.get(k) for k in ("dataset", "seed", "mode", "score", "claimed", "leaks_used", "model", "seconds")}, flush=True)


def summary() -> None:
    results = existing()
    modes = [m for m in MODES if m in set(results["mode"])]
    # Modes are compared only on the seeds that all of them ran.
    seeds = sorted(set.intersection(*(set(results.loc[results["mode"] == m, "seed"]) for m in modes)))
    print(f"Score on rows AutoInsight never saw (ROC AUC, or R² for regression), mean over seeds {seeds}\n")
    table = results[results["seed"].isin(seeds)].pivot_table(index=["task", "dataset"], columns="mode", values="score")[modes]
    print("| Dataset | " + " | ".join(modes) + " |\n|---|" + "---|" * len(modes))
    for (_, name), row in table.iterrows():
        print(f"| {name} | " + " | ".join("–" if pd.isna(v) else f"{v:.3f}" for v in row) + " |")
    if without := [m for m in modes if m != "llm"]:
        print("\nWithout the LLM, mean over all seeds, ± standard deviation\n")
        mean = results.pivot_table(index=["task", "dataset"], columns="mode", values="score")[without]
        std = results.pivot_table(index=["task", "dataset"], columns="mode", values="score", aggfunc="std")[without]
        print("| Dataset | " + " | ".join(without) + " |\n|---|" + "---|" * len(without))
        for (task, name), row in mean.iterrows():
            print(f"| {name} | " + " | ".join(f"{v:.3f} ± {s:.3f}" for v, s in zip(row, std.loc[(task, name)], strict=True)) + " |")
    print("\nOver-promising: the score a run reports minus the score it gets on new rows\n")
    own = results[results["mode"] != "lightgbm"].assign(gap=lambda r: r["claimed"] - r["score"])
    print(own.pivot_table(index="dataset", columns="mode", values="gap").round(3).to_string())
    print("\nLeaking columns still used, runs with a problem reported, mean seconds")
    print(own.groupby("mode").agg(leaks_used=("leaks_used", "sum"), leaks=("leaks", "sum"),
                                  problems=("problems", lambda p: int((p > 0).sum())), runs=("score", "size"),
                                  tuned=("tuned", "mean"), seconds=("seconds", "mean")).round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=[], help="default: all")
    parser.add_argument("--modes", nargs="*", default=["lightgbm", "unreviewed", "rules"], choices=MODES)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--summary", action="store_true", help="only print the tables")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.ERROR)
    if not args.summary:
        benchmark(args.datasets, args.modes, args.seeds)
    summary()


if __name__ == "__main__":
    main()
