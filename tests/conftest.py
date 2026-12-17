import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoinsight.config import Settings
from autoinsight.llm import LLMClient

EXAMPLE = Path(__file__).parents[1] / "examples" / "customer_churn.csv"


class FakeModel:
    """Answers by matching a phrase of the system prompt, and records every message."""

    def __init__(self, answers: dict[str, dict]):
        self.answers = answers
        self.sent: list[str] = []

    def invoke(self, messages):
        system, body = messages[0][1], messages[1][1]
        self.sent.append(body)
        for phrase, answer in self.answers.items():
            if phrase in system:
                return SimpleNamespace(content=f"```json\n{json.dumps(answer)}\n```")
        raise RuntimeError("no scripted answer")


@pytest.fixture
def fake_llm():
    def make(answers: dict[str, dict]) -> tuple[LLMClient, FakeModel]:
        model = FakeModel(answers)
        return LLMClient([("fake", model)]), model

    return make


@pytest.fixture
def fast() -> Settings:
    return Settings(cv_folds=3, tune_trials=3)
