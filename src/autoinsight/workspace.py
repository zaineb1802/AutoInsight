"""Per-run container for everything that must not enter the graph state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from autoinsight.config import Settings
from autoinsight.llm import LLMClient

EventSink = Callable[[dict[str, Any]], None]
# Suspicious columns with their reasons -> the ones to keep, or None when nobody answered.
# The second argument names the columns to drop in that case.
Ask = Callable[[dict[str, str], list[str]], list[str] | None]


@dataclass
class Workspace:
    raw: pd.DataFrame
    llm: LLMClient
    output_dir: Path
    report_path: Path
    settings: Settings = field(default_factory=Settings)
    on_event: EventSink = lambda event: None
    ask: Ask | None = None  # set when a person can be asked during the run

    clean: pd.DataFrame | None = None  # raw after row/column cleaning
    train: pd.DataFrame | None = None
    holdout: pd.DataFrame | None = None
    model: Any = None  # fitted final pipeline

    def emit(self, type_: str, **data: Any) -> None:
        self.on_event({"type": type_, **data})
