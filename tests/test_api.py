import io
import json
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main

from .conftest import EXAMPLE
from .test_pipeline import simple


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOINSIGHT_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("AUTOINSIGHT_TUNE_TRIALS", "3")
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "runner", main.JobRunner(tmp_path / "uploads"))
    return TestClient(main.app)


def read_stream(client, job_id):
    """Follow the stream to its end. Returns (event, data) pairs."""
    events, event = [], "message"
    with client.stream("GET", f"/api/jobs/{job_id}/logs") as response:
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                events.append((event, line[6:]))
                event = "message"
    return events


def test_full_job_streams_the_loop_back(client):
    with EXAMPLE.open("rb") as f:
        upload = client.post("/api/upload", files={"file": ("churn.csv", f)}).json()
    assert upload["preview"]["rows"] == 812

    job = client.post("/api/run", json={"goal": "Predict which customers will churn", "llm": "none",
                                        "source_type": "file", "file_path": upload["path"]}).json()
    events = read_stream(client, job["job_id"])
    sent_back = [json.loads(d)["target"] for e, d in events if e == "loop"]
    assert sent_back == ["goal_parser", "strategy"]
    assert events[-1] == ("message", "[STATUS:done]")

    url = f"/api/jobs/{job['job_id']}"
    done = client.get(url).json()
    assert done["retries"] == 2 and done["best_model"] and len(done["stages_done"]) == 10
    assert client.get(f"{url}/report").json()["markdown"].startswith("# AutoInsight Report")
    assert client.get(f"{url}/model").status_code == 200
    assert client.get(f"{url}/plots/{done['plots'][0]}").headers["content-type"] == "image/png"
    assert client.get(f"{url}/plots/run.json").status_code == 404
    assert client.delete(url).status_code == 200
    assert client.get(url).status_code == 404


def start(client, df, **config):
    upload = client.post("/api/upload", files={"file": ("d.csv", df.to_csv(index=False).encode())}).json()
    body = {"goal": "predict label", "llm": "none", "source_type": "file", "file_path": upload["path"], **config}
    response = client.post("/api/run", json=body)
    assert response.status_code == 200, response.text
    return f"/api/jobs/{response.json()['job_id']}"


def test_predictions_explanations_and_history(client, tmp_path):
    df = simple(200)
    url = start(client, df)
    assert client.get(f"{url}/inputs").status_code == 409
    read_stream(client, url.rsplit("/", 1)[1])

    assert {i["name"]: i["type"] for i in client.get(f"{url}/inputs").json()} == {"a": "number", "b": "number", "c": "number"}
    new = df.drop(columns="label").head(120).to_csv(index=False).encode()
    answer = client.post(f"{url}/predict", files={"file": ("new.csv", new)}).json()
    assert answer["rows"] == 120 and len(answer["records"]) == 100 and sum(answer["summary"].values()) == 120
    assert len(pd.read_csv(io.BytesIO(client.get(f"{url}/predictions").content))) == 120
    wrong = client.post(f"{url}/predict", files={"file": ("new.csv", b"a,b\n1,2\n")})
    assert wrong.status_code == 422 and "missing: c" in wrong.json()["detail"]
    why = client.post(f"{url}/explain", json={"row": {"a": 2, "b": "0", "c": None}}).json()
    assert why["prediction"] == "up" and why["contributions"][0]["column"] == "a"

    # A new API session finds the run again, with its log and results.
    restarted = main.JobRunner(tmp_path / "uploads")
    restarted.restore(tmp_path / "outputs")
    old, new = client.get(url).json(), restarted.list_jobs()[0].view.model_dump(mode="json")
    assert new == old and len(new["logs"]) > 10
    assert client.delete(url).status_code == 200
    again = main.JobRunner(tmp_path / "uploads")
    again.restore(tmp_path / "outputs")
    assert again.list_jobs() == []


def test_run_pauses_for_an_answer(client):
    df = simple(200).assign(code=lambda d: d.label.map({"up": 7, "down": 3}))
    url = start(client, df, ask=True)
    for _ in range(300):
        if question := client.get(url).json()["question"]:
            break
        time.sleep(0.1)
    assert [c["name"] for c in question["columns"]] == ["code"]
    assert client.post(f"{url}/answer", json={"keep": ["code"]}).status_code == 200
    read_stream(client, url.rsplit("/", 1)[1])
    done = client.get(url).json()
    assert done["question"] is None and "code" in done["feature_importance"]
    assert client.post(f"{url}/answer", json={"keep": []}).status_code == 409


def test_errors_reach_the_client(client, tmp_path):
    assert client.post("/api/upload", files={"file": ("a.exe", b"x")}).status_code == 400
    assert client.post("/api/upload", files={"file": ("a.csv", b"")}).status_code == 422

    (tmp_path / "secret.csv").write_text("a,b\n1,2\n")  # outside the upload folder
    job = client.post("/api/run", json={"goal": "predict b please", "llm": "none", "source_type": "file",
                                        "file_path": "../secret.csv"}).json()
    assert read_stream(client, job["job_id"])[-1] == ("message", "[STATUS:failed]")
    assert "File not found" in client.get(f"/api/jobs/{job['job_id']}").json()["error"]
