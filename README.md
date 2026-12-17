# AutoInsight

**Describe what you want to predict in one sentence. It  builds, checks and explains the model.**

AutoInsight is a multi-agent AutoML system. Agents profile your data, plan the preparation, train and tune several models, and write a report. After every step, a reviewer checks the work and sends it back when something is wrong, such as a misleading metric, a column that leaks the answer, or an overfitted model. You get a model whose score you can trust and a pipeline ready for new data.

![A run in progress: the evaluation reviewer has caught a leaking column and sent the work back](docs/live-run.png)

## Features

- **Plain-English goals.** "Predict which customers will churn" is enough. The target, task type and metric are worked out from the goal and the data.
- **Self-correcting pipeline.** Reviewers catch target leakage, class imbalance, overfitting, weak signal and data problems, and route each fix to the agent responsible.
- **Scores you can trust.** Preprocessing is refitted in every cross-validation fold, and forecasts are tested on the latest rows. Repeated entities never appear in both training and test data. A hold-out set is scored only once.
- **Strong models.** scikit-learn and LightGBM models are compared, the best ones are tuned with Optuna, and the decision threshold is tuned to your metric or to the cost of a missed positive.
- **Ready for new data.** The exported pipeline takes raw rows. Predict a whole file or a single row, and see which columns drove each prediction.
- **Any tabular source.** CSV, Excel, JSON, Parquet, a URL or a Google Sheet. Numeric, categorical, boolean, date and free-text columns are detected automatically.
- **LLM optional.** Groq or Gemini add reasoning about column meaning, and the run continues on built-in rules if no key is set or a call fails. Only column names and summary statistics are sent to the LLM, never your rows.
- **Web UI and CLI.** Follow each stage live, answer questions about suspicious columns, explore results and make predictions.

## Quick start

Requires Python 3.12+ and, for the web UI, Node.js 20+.

```bash
git clone https://github.com/zaineb1802/AutoInsight.git
cd AutoInsight
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[api]"
```

To enable LLM reasoning, copy `.env.example` to `.env` and add a [Groq](https://console.groq.com/keys) or [Gemini](https://aistudio.google.com/apikey) API key. This step is optional.

### Web UI

```bash
uvicorn api.main:app --port 8000          # terminal 1
cd ui && npm install && npm run dev       # terminal 2
```

Open http://localhost:5173, upload a dataset, describe your goal and start training. When training finishes, the **Predict** tab scores new rows and explains each prediction.

![The Predict tab: predictions for a file, and the columns behind one of them](docs/predict.png)

### Command line

```bash
autoinsight --csv examples/customer_churn.csv --goal "Predict which customers will churn"
```

Each run writes a report, the trained model, plots and a full decision log to `outputs/<run>/`.

| Option | Description |
|---|---|
| `--csv`, `--excel`, `--json`, `--parquet`, `--url`, `--gsheet` | Data source (one required) |
| `--goal` | What to predict, in plain English (required) |
| `--target COLUMN` | Set the target column explicitly |
| `--keep COLUMN` | Never drop this column; repeatable |
| `--split auto\|random\|time\|group` | How to choose test rows: random, latest, or unseen entities |
| `--split-column COLUMN` | Date or entity column for `time` and `group` splits |
| `--miss-cost N` | Two-class targets: a missed positive costs as much as N false alarms |
| `--ask` | Ask before dropping a column suspected of leakage |
| `--llm auto\|groq\|gemini\|none` | LLM provider; `none` uses built-in rules only |
| `--output PATH` | Where to write the report |

### Using a trained model

```bash
autoinsight predict --model outputs/<run>/model.pkl --data new_rows.csv --output predictions.csv
```

Or load it in Python, in an environment with `autoinsight` installed:

```python
import pickle
import pandas as pd

model = pickle.load(open("outputs/<run>/model.pkl", "rb"))
predictions = model.predict(pd.read_csv("new_rows.csv"))
```

## How it works

```mermaid
flowchart LR
    G[Goal] --> E[Explore] --> S[Plan] --> C[Clean] --> F[Features] --> M[Train] --> V[Evaluate] --> T[Tune] --> H[Final test] --> R[Report]
    E -. wrong task, metric or split .-> G
    V -. leakage .-> S
    V -. weak signal .-> F
    V -. overfitting .-> M
```

Each stage is a LangGraph node with its own agent. A reviewer checks the result and returns typed findings. A blocking finding becomes a work item that names the stage to fix and the action to take, and the graph routes back to that stage. A repeated problem gets a different remedy each time. When the retry budget runs out, the run continues and the problem is reported at the top of the report and in the UI.

| Stage | Agent | Reviewer checks |
|---|---|---|
| Goal | Finds the target, task type and metric | Covered by the Explore review |
| Explore | Profiles every column against the target | Task, metric and test split fit the data and the goal |
| Plan | Assigns each column a treatment and picks candidate models | Every column is covered; no column leaks the target |
| Clean | Fixes types, removes duplicates and unusable columns | Enough rows remain; every class can be cross-validated |
| Features | Builds the encoding pipeline | Feature count suits the number of rows |
| Train | Cross-validates the candidate models | At least two models worked |
| Evaluate | Compares to a baseline; measures per-class recall and importance | Score is not suspicious, weak, overfitted or blind to a class |
| Tune | Tunes the best models and the decision threshold | Each change must win on separate folds |
| Final test | Scores the hold-out set and exports the model | |
| Report | Writes the Markdown report | |

The LLM proposes and the code verifies. A plan edited by the LLM must beat the rule-based plan in cross-validation to be used. Columns the LLM is certain about are dropped as leaks; doubtful ones are reported, or decided by you with `--ask`.

## Benchmarks

Tested on 13 public datasets from OpenML. Each model was scored on a quarter of the rows that AutoInsight never saw, with leaking columns blanked as they would be at prediction time. Scores are ROC AUC for classification and R² for regression, averaged over three seeds, with no LLM.

| Dataset | LightGBM (default) | AutoInsight |
|---|---|---|
| Adult income | 0.912 | **0.913** |
| Bank marketing | 0.718 | **0.766** |
| German credit | 0.774 | **0.808** |
| Diabetes | 0.801 | **0.817** |
| Telco churn | 0.832 | **0.846** |
| Titanic | 0.818 | **0.845** |
| Diamonds | 0.968 | **0.973** |
| Medical insurance | 0.855 | **0.877** |
| Software defects | **0.798** | 0.797 |
| Bike sharing | **0.936** | 0.931 |
| House prices | **0.846** | 0.815 |
| Wine quality | **0.440** | 0.407 |

The biggest gains come from leak detection. On Titanic, a model that uses the `boat` and `body` columns reports 0.99 in testing but scores 0.78 on new passengers. AutoInsight removes both columns and scores 0.85. With an LLM, AutoInsight also catches leaks that only a column's meaning reveals, such as a call duration that is known only after the call.

The 13th dataset, Parkinson's, asks for scores of patients the model has never seen. No method beats predicting the average there, LightGBM included.

Reproduce with `python benchmarks/run.py`, or add `--modes llm` to include LLM runs.

## Configuration

Set these in `.env` or as environment variables.

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | | Enables Groq |
| `GEMINI_API_KEY` | | Enables Gemini (`GOOGLE_API_KEY` also works) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Gemini model |
| `AUTOINSIGHT_MAX_RETRIES` | `2` | Times each stage can be sent back |
| `AUTOINSIGHT_CV_FOLDS` | `5` | Cross-validation folds |
| `AUTOINSIGHT_TEST_SIZE` | `0.2` | Share of rows held out for the final test |
| `AUTOINSIGHT_SEED` | `42` | Random seed |
| `AUTOINSIGHT_MAX_CV_ROWS` | `20000` | Rows sampled for model comparison |
| `AUTOINSIGHT_MAX_FIT_ROWS` | `200000` | Rows sampled for the final fit |
| `AUTOINSIGHT_TUNE_TRIALS` | `25` | Tuning trials per model; `0` disables tuning |
| `AUTOINSIGHT_TUNE_SECONDS` | `30` | Tuning time limit per model |
| `AUTOINSIGHT_ANSWER_SECONDS` | `600` | How long a run waits for your answer to a question |
| `AUTOINSIGHT_OUTPUT_DIR` | `outputs` | Where runs are saved |

## Project structure

```text
src/autoinsight/
├── agents/      one agent per stage, the reviewers and their fix actions
├── tools/       deterministic code: loading, profiling, cleaning, features, modeling, inference
├── schemas/     typed contracts between agents and reviewers
├── graph.py     LangGraph workflow, built from stages.py
├── pipeline.py  run() entry point
├── tasks.py     metrics, models and search spaces
├── llm.py       Groq and Gemini client with failover
└── cli.py       command line
api/             FastAPI service with live progress over Server-Sent Events
ui/              React web app
benchmarks/      benchmark on public datasets
tests/
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The API documentation is served at http://localhost:8000/docs.

To extend AutoInsight:
- **Add a review check:** return a `Finding` from the stage's function in `agents/reviewers.py`.
- **Add a stage:** add it to `stages.py` and register its agent in `graph.py`. The API and UI pick it up automatically.
- **Add a model:** edit `tasks.py`.

## Limitations

- Time series use only the columns in each row; lag features are not generated.
- Tuning has a time limit, so results vary slightly with machine speed.
- The API has no authentication. Run it locally or behind your own access control.
- Exported models are pickle files: load only models you trust.

## License

[MIT](LICENSE)
