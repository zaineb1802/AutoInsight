"""AutoInsight API. Start it from the repository root: `uvicorn api.main:app`.

POST   /api/upload               store a dataset and return a preview
POST   /api/run                  start a job
GET    /api/stages               pipeline stages in order
GET    /api/jobs                 all jobs, newest first (without logs)
GET    /api/jobs/{id}            status and results
GET    /api/jobs/{id}/logs       live stream (SSE)
GET    /api/jobs/{id}/report     Markdown report
GET    /api/jobs/{id}/model      trained pipeline (.pkl)
GET    /api/jobs/{id}/plots/{n}  one plot (.png)
POST   /api/jobs/{id}/answer     answer a question the run is paused on
GET    /api/jobs/{id}/inputs     columns the model needs, with typical values
POST   /api/jobs/{id}/predict    predict a file of new rows
GET    /api/jobs/{id}/predictions  the last predicted file (.csv)
POST   /api/jobs/{id}/explain    predict one row and say why
DELETE /api/jobs/{id}            forget a job (its results in outputs/ are kept)
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from api.models import Answer, ExplainRequest, JobResponse, JobStatus, RunConfig
from api.runner import Job, JobRunner
from autoinsight import __version__
from autoinsight.config import Settings
from autoinsight.errors import InputValidationError
from autoinsight.stages import STAGES
from autoinsight.tools.inference import Predictor, plain
from autoinsight.tools.io import FILE_TYPES, load_file

UPLOAD_DIR = Path("data/uploads")
HEARTBEAT_SECONDS = 15
PREDICTIONS_SHOWN = 100
PREDICTIONS_FILE = "predictions.csv"

app = FastAPI(title="AutoInsight API", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
runner = JobRunner(UPLOAD_DIR)
runner.restore(Settings().output_dir)


def _job(job_id: str) -> Job:
    if job := runner.get(job_id):
        return job
    raise HTTPException(404, "Job not found")


def _finished_file(job_id: str, path: Path, what: str) -> Path:
    if _job(job_id).view.status != JobStatus.DONE:
        raise HTTPException(409, f"{what} is not ready")
    if not path.exists():
        raise HTTPException(404, f"This run produced no {what.lower()}")
    return path


async def _store(file: UploadFile) -> tuple[Path, pd.DataFrame]:
    """Save an uploaded dataset under a new name and read it."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in FILE_TYPES:
        raise HTTPException(400, f"Unsupported file type '{suffix or 'none'}'. Supported: {', '.join(sorted(FILE_TYPES))}.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{uuid.uuid4()}{suffix}"
    path.write_bytes(await file.read())
    try:
        df = await run_in_threadpool(load_file, path)
    except InputValidationError as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc).replace(path.name, file.filename or "the file")) from exc
    df.columns = df.columns.astype(str)
    return path, df


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> dict:  # noqa: B008
    path, df = await _store(file)
    return {
        "file_id": path.stem,
        "filename": file.filename,
        "path": path.name,
        "suffix": path.suffix,
        "preview": {
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in zip(df.columns, df.dtypes, strict=True)},
            "head": df.head(5).astype(object).where(df.head(5).notna(), "").astype(str).to_dict(orient="records"),
        },
    }


@app.post("/api/run", response_model=JobResponse)
async def run_job(config: RunConfig) -> JobResponse:
    return runner.submit(str(uuid.uuid4()), config, Settings()).view


@app.get("/api/stages")
async def list_stages() -> list[dict]:
    return [s._asdict() for s in STAGES]


@app.get("/api/jobs", response_model=list[JobResponse], response_model_exclude={"logs", "timeline"})
async def list_jobs() -> list[JobResponse]:
    return [job.view for job in runner.list_jobs()]


@app.get("/api/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str) -> JobResponse:
    return _job(job_id).view


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str) -> dict:
    if not runner.delete(job_id):
        raise HTTPException(404, "Job not found")
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/report")
async def get_report(job_id: str) -> dict:
    path = _finished_file(job_id, _job(job_id).report_path, "Report")
    return {"job_id": job_id, "markdown": path.read_text(encoding="utf-8")}


@app.get("/api/jobs/{job_id}/model")
async def download_model(job_id: str) -> FileResponse:
    path = _finished_file(job_id, _job(job_id).model_path, "Model")
    return FileResponse(path, filename=f"autoinsight-model-{job_id[:8]}.pkl", media_type="application/octet-stream")


@app.post("/api/jobs/{job_id}/answer")
async def answer_question(job_id: str, answer: Answer) -> dict:
    if not _job(job_id).answer(answer.keep):
        raise HTTPException(409, "This run is not waiting for an answer")
    return {"keep": answer.keep}


@lru_cache(maxsize=4)
def _load_predictor(path: Path) -> Predictor:
    return Predictor(path)


async def _with_model(job_id: str, work):
    """Run `work(predictor)` off the event loop and turn unusable input into a 422."""
    path = _finished_file(job_id, _job(job_id).model_path, "Model")
    try:
        return await run_in_threadpool(lambda: work(_load_predictor(path)))
    except InputValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/jobs/{job_id}/inputs")
async def get_inputs(job_id: str) -> list[dict]:
    return await _with_model(job_id, lambda p: p.describe_inputs())


@app.post("/api/jobs/{job_id}/explain")
async def explain_row(job_id: str, request: ExplainRequest) -> dict:
    return await _with_model(job_id, lambda p: p.explain(request.row, request.threshold))


@app.post("/api/jobs/{job_id}/predict")
async def predict_file(
    job_id: str, file: UploadFile = File(...), threshold: float | None = Form(None, gt=0, lt=1),  # noqa: B008
) -> dict:
    """Predict every row of a file. Returns the first rows; the rest is in /predictions."""
    path, df = await _store(file)
    try:
        result = await _with_model(job_id, lambda p: p.predict(df, threshold))
    finally:
        path.unlink(missing_ok=True)
    await run_in_threadpool(result.to_csv, _job(job_id).output_dir / PREDICTIONS_FILE, index=False)
    added = [c for c in result.columns if c not in df.columns]
    predicted = result[added[0]]
    if _job(job_id).view.task_type == "regression":
        summary = {k: round(float(getattr(predicted, k)()), 4) for k in ("min", "mean", "max")}
    else:
        summary = {str(k): int(v) for k, v in predicted.value_counts().items()}
    head = result.head(PREDICTIONS_SHOWN)
    return {
        "rows": len(result),
        "added": added,
        "summary": summary,
        "records": [{c: plain(v) for c, v in zip(head.columns, row, strict=True)} for row in head.itertuples(index=False)],
    }


@app.get("/api/jobs/{job_id}/predictions")
async def download_predictions(job_id: str) -> FileResponse:
    path = _finished_file(job_id, _job(job_id).output_dir / PREDICTIONS_FILE, "Predictions")
    return FileResponse(path, filename=f"predictions-{job_id[:8]}.csv", media_type="text/csv")


@app.get("/api/jobs/{job_id}/plots/{name}")
async def get_plot(job_id: str, name: str) -> FileResponse:
    job = _job(job_id)
    if name not in job.view.plots:
        raise HTTPException(404, "Plot not found")
    return FileResponse(job.output_dir / "plots" / name, media_type="image/png")


@app.get("/api/jobs/{job_id}/logs")
async def stream_job(job_id: str, last_event_id: str | None = Header(None)) -> StreamingResponse:
    """Replay the job from the start (or after Last-Event-ID), then follow it live.

    Log lines are default `message` events. `stage`, `review` and `loop` events carry JSON.
    The stream ends with the message `[STATUS:done]` or `[STATUS:failed]`.
    """
    job = _job(job_id)
    position = int(last_event_id) + 1 if last_event_id and last_event_id.isdigit() else 0

    async def generate(cursor: int) -> AsyncGenerator[str]:
        last_sent = time.monotonic()
        while True:
            finished = job.finished  # read first, so nothing appended before it is missed
            while cursor < len(job.stream):
                event, data = job.stream[cursor]
                text = data if event == "message" else json.dumps(data)
                yield f"id: {cursor}\nevent: {event}\ndata: {text}\n\n"
                cursor += 1
                last_sent = time.monotonic()
            if finished:
                yield f"data: [STATUS:{job.view.status.value}]\n\n"
                return
            if time.monotonic() - last_sent > HEARTBEAT_SECONDS:
                yield ": keep-alive\n\n"
                last_sent = time.monotonic()
            await asyncio.sleep(0.2)

    return StreamingResponse(
        generate(position), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
