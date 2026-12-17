"""Runs jobs in worker threads and records what each one streams to its clients.

Every job is saved as job.json in its output folder, so the history survives a restart.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from api.models import DataSource, JobResponse, JobStatus, Question, RunConfig, SuspectColumn
from autoinsight.cli import split_plan
from autoinsight.config import Settings
from autoinsight.errors import InputValidationError
from autoinsight.pipeline import RunResult, run
from autoinsight.stages import LABELS
from autoinsight.tools.io import load_file, load_google_sheet, load_url

logger = logging.getLogger("autoinsight.api.runner")

# Identifies the job a log record belongs to, so concurrent jobs never mix their logs.
_current_job: ContextVar[str | None] = ContextVar("current_job", default=None)


JOB_FILE = "job.json"


@dataclass
class Job:
    view: JobResponse
    output_dir: Path
    # Ordered (event, data) pairs. Append-only, so SSE readers can follow it with an index.
    stream: list[tuple[str, Any]] = field(default_factory=list)
    finished: bool = False
    _answer: list[str] | None = None
    _answered: threading.Event = field(default_factory=threading.Event)

    @property
    def report_path(self) -> Path:
        return self.output_dir / "report.md"

    @property
    def model_path(self) -> Path:
        return self.output_dir / "model.pkl"

    def ask(self, columns: dict[str, str], drops: list[str], wait: float) -> list[str] | None:
        """Pause this job's thread until the user answers. None after `wait` seconds."""
        self._answered.clear()
        self._answer = None
        self.view.question = Question(deadline=time.time() + wait, columns=[
            SuspectColumn(name=c, reason=reason, drop=c in drops) for c, reason in columns.items()])
        self.log(f"[QUESTION] Waiting for an answer about: {', '.join(columns)}")
        self._answered.wait(wait)
        self.view.question = None
        self.log("[ANSWER] " + ("None, so the suspected columns are dropped" if self._answer is None
                                else f"Keep: {', '.join(self._answer) or 'none of them'}"))
        return self._answer

    def answer(self, keep: list[str] | None) -> bool:
        if self.view.question is None or self._answered.is_set():
            return False
        self._answer = keep
        self._answered.set()
        return True

    def save(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        record = {"view": self.view.model_dump(mode="json", exclude={"logs", "timeline", "question"}), "stream": self.stream}
        temporary = self.output_dir / f"{JOB_FILE}.tmp"
        temporary.write_text(json.dumps(record), encoding="utf-8")
        temporary.replace(self.output_dir / JOB_FILE)

    @classmethod
    def load(cls, path: Path) -> Job:
        record = json.loads(path.read_text(encoding="utf-8"))
        job = cls(JobResponse(**record["view"]), path.parent, [tuple(e) for e in record["stream"]], finished=True)
        job.view.logs = [data for event, data in job.stream if event == "message"]
        job.view.timeline = [data for event, data in job.stream if event != "message"]
        if job.view.status in (JobStatus.PENDING, JobStatus.RUNNING):
            job.view.status, job.view.current_stage = JobStatus.FAILED, None
            job.view.error = "The API was stopped while this run was in progress."
            job.view.elapsed_seconds = 0
        return job

    def log(self, text: str) -> None:
        for line in text.splitlines():  # a newline would break the SSE frame
            self.view.logs.append(line)
            self.stream.append(("message", line))

    def event(self, event: dict[str, Any]) -> None:
        """Receives structured events from the graph."""
        event = {**event, "time": time.time()}
        self.view.timeline.append(event)
        if event["type"] == "stage":
            label = LABELS[event["stage"]]
            if event["status"] == "running":
                self.view.current_stage = label
                # A re-run stage is in progress again, and so is everything after it.
                if label in self.view.stages_done:
                    del self.view.stages_done[self.view.stages_done.index(label):]
            elif event["status"] == "done":
                self.view.stages_done.append(label)
        elif event["type"] == "loop":
            self.view.retries += 1
        self.stream.append((event["type"], event))


class _JobLogHandler(logging.Handler):
    def __init__(self, job: Job) -> None:
        super().__init__(logging.INFO)
        self.job = job
        self.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        if _current_job.get() == self.job.view.job_id:
            self.job.log(self.format(record))


class JobRunner:
    def __init__(self, upload_dir: Path, max_workers: int = 2) -> None:
        self.upload_dir = upload_dir
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        logging.getLogger("autoinsight").setLevel(logging.INFO)

    def restore(self, output_dir: Path) -> None:
        """Bring back the jobs of earlier API sessions."""
        for path in output_dir.glob(f"*/{JOB_FILE}"):
            try:
                job = Job.load(path)
            except (ValueError, KeyError) as exc:
                logger.warning("Could not restore %s: %s", path, exc)
                continue
            self._jobs[job.view.job_id] = job

    def submit(self, job_id: str, config: RunConfig, settings: Settings) -> Job:
        view = JobResponse(job_id=job_id, status=JobStatus.PENDING, goal=config.goal, created_at=time.time(),
                           miss_cost=config.miss_cost)
        job = Job(view, settings.output_dir / job_id)
        job.save()
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run, job, config, settings)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.view.created_at, reverse=True)

    def delete(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        job.answer(None)  # do not leave its thread waiting
        (job.output_dir / JOB_FILE).unlink(missing_ok=True)
        return True

    def _run(self, job: Job, config: RunConfig, settings: Settings) -> None:
        view = job.view
        token = _current_job.set(view.job_id)
        handler = _JobLogHandler(job)
        package_logger = logging.getLogger("autoinsight")
        package_logger.addHandler(handler)
        try:
            view.status = JobStatus.RUNNING
            view.current_stage = "Loading data"
            job.log(f"[START] Job {view.job_id}")
            df = self._load(config, job)
            result = run(df, config.goal, job.output_dir, llm=config.llm.value, target=config.target or None,
                         keep_columns=config.keep_columns, split=split_plan(config.split, config.split_column),
                         miss_cost=config.miss_cost, settings=settings, on_event=job.event,
                         ask=(lambda columns, drops: job.ask(columns, drops, settings.answer_seconds)) if config.ask else None)
            _fill(view, result)
            status = JobStatus.DONE
            job.log(f"[DONE] Finished with {view.retries} correction loop(s) and {len(view.problems)} unresolved problem(s)")
        except (InputValidationError, RuntimeError) as exc:  # explained to the user, no traceback needed
            status = JobStatus.FAILED
            view.error = str(exc)
            job.log(f"[FAILED] {exc}")
        except Exception as exc:
            status = JobStatus.FAILED
            view.error = f"Unexpected error: {exc}"
            logger.exception("[FAILED] Unexpected error")
        finally:
            package_logger.removeHandler(handler)
            _current_job.reset(token)
        view.current_stage = None
        view.finished_at = time.time()
        view.elapsed_seconds = round(view.finished_at - view.created_at, 1)
        view.status = status
        if self.get(view.job_id):  # not deleted in the meantime
            job.save()
        job.finished = True

    def _load(self, config: RunConfig, job: Job) -> pd.DataFrame:
        if config.source_type == DataSource.URL:
            job.log(f"[DATA] Downloading {config.url}")
            return load_url(config.url or "")
        if config.source_type == DataSource.GSHEET:
            job.log("[DATA] Downloading Google Sheet")
            return load_google_sheet(config.gsheet_url or "")
        # Only the file name is used: clients must not be able to read other server paths.
        name = Path((config.file_path or "").replace("\\", "/")).name
        if not name:
            raise InputValidationError("No file was uploaded.")
        job.log(f"[DATA] Loading {name}")
        return load_file(self.upload_dir / name)


def _fill(view: JobResponse, result: RunResult) -> None:
    state = result.state
    view.task_type = state.get("task_type")
    view.target_column = state.get("target_column")
    view.metric = state.get("metric")
    view.split = state.get("split", view.split)
    view.model_results = state.get("leaderboard", [])
    view.problems = list(dict.fromkeys(state.get("degradations", [])))
    view.plots = state.get("plots", [])
    if final := state.get("final"):
        view.best_model = final.model_name
        view.best_score = final.holdout.get(view.metric)
        view.best_r2 = final.holdout.get("r2")
        view.cv_score = final.cv_score
        view.holdout = final.holdout
        view.baseline_score = final.baseline_holdout
        view.confusion = final.confusion
        view.positive = final.positive
        view.threshold = final.threshold
        view.threshold_curve = final.threshold_curve
        view.cost = final.cost
        view.baseline_cost = final.baseline_cost
        view.n_train = final.n_train
        view.n_holdout = final.n_holdout
        view.feature_importance = final.feature_importance
