"""Using an exported model: predictions for new rows, and why the model made one.

Explanations are Shapley values estimated by sampling. They work on the raw input columns, so
they hold for any model and need no knowledge of the encoding: columns of a typical row are
switched to the explained row's values in random order, and each switch is credited with the
change in the prediction. The credits add up to the prediction minus the average prediction.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import FixedThresholdClassifier

from autoinsight.errors import InputValidationError
from autoinsight.tools.preprocessing import normalize_frame

BACKGROUND_ROWS = 200
ORDERINGS = 40
BACKGROUND_FILE = "background.pkl"
PREDICTION, PROBABILITY = "prediction", "probability"


def save_background(output_dir: Path, train: pd.DataFrame, inputs: list[str], seed: int) -> None:
    """Keep a few training rows next to the model: explanations compare against them."""
    sample = train[inputs].sample(min(BACKGROUND_ROWS, len(train)), random_state=seed)
    sample.reset_index(drop=True).to_pickle(output_dir / BACKGROUND_FILE)


class Predictor:
    """An exported model with what is needed to use it. Load only models you trust: they are pickles."""

    def __init__(self, model_path: Path) -> None:
        with model_path.open("rb") as f:
            self.model = pickle.load(f)
        background = model_path.parent / BACKGROUND_FILE
        self.background: pd.DataFrame | None = pd.read_pickle(background) if background.exists() else None
        step = self.model.named_steps["build"]
        self.inputs = [*step.numeric, *step.boolean, *step.datetime, *step.categorical, *step.text, *step.name_title]
        self.numeric = set(step.numeric)
        self.classes = list(getattr(self.model, "classes_", []))
        final = self.model.named_steps["model"]
        self.threshold = final.threshold if isinstance(final, FixedThresholdClassifier) else None
        self.positive = final.pos_label if self.threshold is not None else None

    def _check(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        rows.columns = [str(c).strip() for c in rows.columns]
        if missing := [c for c in self.inputs if c not in rows.columns]:
            raise InputValidationError(f"These columns are needed but missing: {', '.join(missing)}")
        if rows.empty:
            raise InputValidationError("There are no rows to predict.")
        return rows

    def predict(self, rows: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        """The given rows plus a prediction, and for classes the probability behind it."""
        rows = self._check(rows)
        out = rows.copy()
        names = {n: n if n not in rows.columns else f"model_{n}" for n in (PREDICTION, PROBABILITY)}
        if not self.classes:
            out[names[PREDICTION]] = np.round(self.model.predict(rows), 6)
            return out
        chance = self.model.predict_proba(rows)
        if self.threshold is None:
            picked = chance.argmax(axis=1)
        else:
            yes = self.classes.index(self.positive)
            limit = self.threshold if threshold is None else threshold
            picked = np.where(chance[:, yes] >= limit, yes, 1 - yes)
        out[names[PREDICTION]] = [self.classes[i] for i in picked]
        out[names[PROBABILITY]] = np.round(chance[np.arange(len(chance)), picked], 4)
        return out

    def explain(self, row: dict[str, Any], threshold: float | None = None, seed: int = 0) -> dict[str, Any]:
        """One prediction with each column's share in it, largest first."""
        if self.background is None:
            raise InputValidationError("This run was made by an older version and has no data for explanations.")
        frame = normalize_frame(self._check(pd.DataFrame([row]))[self.inputs].astype(object))
        result = self.predict(frame, threshold).iloc[0]

        rng = np.random.default_rng(seed)
        width = len(self.inputs)
        background = self.background[self.inputs].astype(object)
        orders = [rng.permutation(width) for _ in range(ORDERINGS // 2)]
        orders += [o[::-1] for o in orders]  # the reverse order cancels much of the noise
        starts = background.iloc[rng.choice(len(background), len(orders), replace=len(background) < len(orders))].to_numpy()
        wanted = frame.iloc[0].to_numpy(dtype=object)

        steps = np.empty((len(orders) * (width + 1), width), dtype=object)
        for i, order in enumerate(orders):
            current = starts[i].copy()
            steps[i * (width + 1)] = current
            for j, column in enumerate(order, 1):
                current[column] = wanted[column]
                steps[i * (width + 1) + j] = current
        data = pd.DataFrame(steps, columns=self.inputs)
        if self.classes:
            label = result[PREDICTION]
            values = self.model.predict_proba(data)[:, self.classes.index(label)]
        else:
            values = self.model.predict(data)
        values = values.reshape(len(orders), width + 1)

        credit = np.zeros(width)
        for i, order in enumerate(orders):
            credit[order] += np.diff(values[i])
        credit /= len(orders)
        ranked = sorted(range(width), key=lambda k: -abs(credit[k]))
        return {
            "prediction": plain(result[PREDICTION]),
            "probability": plain(result.get(PROBABILITY)),
            "average": float(values[:, 0].mean()),
            "value": float(values[:, -1].mean()),
            "contributions": [
                {"column": self.inputs[k], "value": plain(wanted[k]), "effect": float(credit[k])} for k in ranked],
        }

    def describe_inputs(self) -> list[dict[str, Any]]:
        """Each input with a typical value, and the choices when there are few. Used to build a form."""
        if self.background is None:
            return [{"name": c, "type": "text", "typical": None, "options": []} for c in self.inputs]
        described = []
        for c in self.inputs:
            values = self.background[c].dropna()
            levels = values.astype(str).value_counts()
            if c in self.numeric and (numbers := pd.to_numeric(values, errors="coerce").dropna()).size:
                typical = float(numbers.median())
                typical = int(typical) if (numbers % 1 == 0).all() else round(typical, 4)
                described.append({"name": c, "type": "number", "typical": typical, "options": []})
            else:
                described.append({"name": c, "type": "text", "typical": levels.index[0] if len(levels) else None,
                                  "options": sorted(levels.index) if len(levels) <= 30 else []})
        return described


def plain(value: Any) -> Any:
    """A JSON-safe scalar."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    value = value.item() if isinstance(value, np.generic) else value
    return value if isinstance(value, (int, float, str, bool)) else str(value)
