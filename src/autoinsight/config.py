"""Runtime settings. Every value can be overridden by an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(os.getenv("AUTOINSIGHT_DOTENV") or find_dotenv(usecwd=True), override=False)


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    # How many times a stage may be sent back before the run degrades and moves on.
    max_retries: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_MAX_RETRIES", "2")))
    cv_folds: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_CV_FOLDS", "5")))
    test_size: float = field(default_factory=lambda: float(_env("AUTOINSIGHT_TEST_SIZE", "0.2")))
    seed: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_SEED", "42")))
    # Larger training sets are sampled to this size for the leaderboard / the final fit.
    max_cv_rows: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_MAX_CV_ROWS", "20000")))
    max_fit_rows: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_MAX_FIT_ROWS", "200000")))
    # Hyperparameter search on the two best models. 0 trials turns it off.
    tune_trials: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_TUNE_TRIALS", "25")))
    tune_seconds: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_TUNE_SECONDS", "30")))  # per model
    # How long a run waits for an answer before it goes on with the cautious choice.
    answer_seconds: int = field(default_factory=lambda: int(_env("AUTOINSIGHT_ANSWER_SECONDS", "600")))
    review: bool = True  # False passes every stage unchecked; the benchmark uses it as a comparison
    output_dir: Path = field(default_factory=lambda: Path(_env("AUTOINSIGHT_OUTPUT_DIR", "outputs")))

    # Input validation thresholds
    min_rows: int = 30
    max_target_missing: float = 0.5
    max_overall_missing: float = 0.8
