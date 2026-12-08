# Airline Passenger Satisfaction – Cloud DataOps Pipeline (Assignment 1)

AIMLCZG549 · API-driven Cloud Native Solutions

A Prefect Cloud data pipeline that ingests the Kaggle *Airline Passenger
Satisfaction* dataset, validates it, preprocesses it (1.3), runs EDA (1.4) and
**runs automatically every 2 minutes** (1.5). Every run, task state and log line
appears on the Prefect Cloud dashboard. Details of the application (flows,
deployment, runs, task runs, logs, artifacts) are read back through the
**Prefect Cloud REST API** (Sub-objective 2) using a Python client and a
Postman collection.

## Business understanding (1.1)

**Problem.** Close to half of an airline's passengers (56.6% in this dataset)
leave neutral or dissatisfied. Dissatisfied passengers are less likely to fly
with the airline again and more likely to switch to a competitor, so lost
satisfaction becomes lost revenue. The airline has limited budget for service
improvements and needs to know **which parts of the journey matter most to
passenger satisfaction** and where to invest first.

**Data science question.** Given a passenger's profile (customer type, age,
type of travel, class, flight distance), their ratings of 14 service areas
(Wi-Fi, online boarding, seat comfort, cleanliness, …) and the departure and
arrival delays, which factors best separate *satisfied* from
*neutral/dissatisfied* passengers, and can satisfaction be predicted from them?

**Who uses the answer.**
- *Customer-experience and product teams*: decide which services to improve
  first.
- *Operations*: see how much delays affect satisfaction compared with service
  quality.
- *Marketing and loyalty teams*: find the segments at risk, such as
  personal-travel or Economy passengers and disloyal customers.

**How the pipeline answers it.** Each run, every 2 minutes, the pipeline
recomputes correlations, associations and feature importance, plus a baseline
classifier used only to check how predictive the features are. The results
appear on the Prefect Cloud dashboard. In the current runs, **online
boarding**, **in-flight Wi-Fi**, **travel class** and **business travel** rank
as the strongest drivers, and a random-forest baseline reaches about 96%
accuracy (ROC-AUC 0.99) on the held-out test set. That means the survey
features are enough to tell where satisfaction is won or lost.

**Success criteria.** The pipeline runs automatically and reliably, which
shows on the dashboard as a stream of completed runs. Each run produces a
ranked list of satisfaction drivers that a non-technical stakeholder can act
on. A simple baseline model clearly beats the 56.6% majority-class rate.

## Project structure

```
airline-satisfaction-dataops/
├── config.py                  # paths, schema/data contract, thresholds, schedule
├── data/raw/                  # train.csv + test.csv from Kaggle (129,880 rows)
├── data/processed/            # clean, normalised, standardised, encoded datasets (generated)
├── tasks/
│   ├── ingestion.py           # ingest-data, validate-data-contract (quality gates)
│   ├── preprocessing.py       # summary stats, missing values, dtypes, imputation, normalisation
│   ├── eda.py                 # correlation, chi-square/Cramér's V, binning, encoding, feature importance, baseline model
│   ├── visualization.py       # 14 univariate/bivariate charts + run report artifact
│   └── utils.py               # file logging + Prefect artifact helpers
├── flows/main_flow.py         # parent flow + preprocessing-flow + eda-flow sub-flows
├── deploy.py                  # creates the deployment, schedule = every 120 s
├── api/prefect_api_client.py  # Prefect Cloud REST API client (detail retrieval + status-code tests)
├── postman/                   # Postman collection + environment (14 requests with tests)
├── tests/test_pipeline.py     # unit tests (pytest)
├── .github/workflows/ci.yml   # CI: tests on push/PR, then triggers a Prefect Cloud run
├── outputs/plots/             # charts (regenerated every run)
├── outputs/reports/           # CSV reports + run_history.csv (regenerated every run)
├── outputs/api_responses/     # JSON request/response samples saved by the API client
└── logs/pipeline.log          # local copy of every run's logs
```

## Step-by-step: run it on your Mac

### 1. Install (once)
```bash
cd "<this folder>"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Connect to Prefect Cloud (once)
1. Sign up free at https://app.prefect.cloud (a workspace is created for you).
2. In the terminal: `prefect cloud login` → choose **Log in with a web browser** → pick your workspace.
3. Check: `prefect config view` should show `PREFECT_API_URL=https://api.prefect.cloud/api/accounts/<account_id>/workspaces/<workspace_id>`.

### 3. Run the pipeline once (sanity check, ~20 s)
```bash
python -m flows.main_flow
pytest -q tests          # optional: 4 unit tests
```
Open Prefect Cloud → **Runs**: you'll see the parent flow and its two sub-flows completed.

### 4. Deploy with the every-2-minutes schedule
```bash
python deploy.py
```
Leave this terminal open. Prefect Cloud → **Deployments** shows
`airline-satisfaction-every-2-min` with schedule *Every 2 minutes*; a new run
starts every 120 s. Stop with `Ctrl+C` when you're done (then pause the
schedule in the UI so runs don't pile up as "Late").

### 5. Explore the Cloud dashboard (take screenshots here)
- **Dashboard** – flow-run activity graph, success rate.
- **Runs** – timeline of runs every 2 minutes; click a run → **graph** of all tasks and sub-flows, **Logs** tab, **Task runs** tab, **Artifacts** tab.
- **Deployments → airline-satisfaction-every-2-min** – schedule, runs, parameters.
- **Artifacts** – `pipeline-run-report` (markdown summary), `data-quality-gates`, `summary-statistics`, `missing-values`, `imputation-log`, `normalization-check`, `correlation-with-target`, `categorical-association`, `binning-summary`, `encoding-map`, `feature-importance`, `baseline-model-metrics`, `pipeline-run-history`.

### 6. API access – Python client
Needs the pipeline to have run at least once and `deploy.py` to have registered the deployment.
```bash
python api/prefect_api_client.py            # read-only: 6 application details + status-code checks
python api/prefect_api_client.py --trigger  # also creates a run through the API (expects 201)
```
JSON request/response samples are saved to `outputs/api_responses/`.

### 7. API access – Postman
1. Prefect Cloud → click your avatar → **API keys** → *Create API key* (copy it).
2. Account ID and workspace ID: from `prefect config view` (the two UUIDs in `PREFECT_API_URL`).
3. Postman → **Import** both files in `postman/`. Select the *Prefect Cloud* environment and paste the 3 values.
4. Run requests 01 → 14 in order (or **Run collection**). Each request has tests for status code, response time and content; requests 12-14 deliberately expect 404, 422 and 401.
5. Screenshot each request with its response and the *Test Results* tab, plus the Collection Runner summary.

| # | Request | Endpoint | Expected |
|---|---|---|---|
| 01 | Flow details | `GET /flows/name/{flow_name}` | 200 |
| 02 | List flows | `POST /flows/filter` | 200 |
| 03 | Deployment details (schedule) | `GET /deployments/name/{flow}/{deployment}` | 200 |
| 04 | Deployment by id | `GET /deployments/{id}` | 200 |
| 05 | Flow-run history | `POST /flow_runs/filter` | 200 |
| 06 | Completed-run count | `POST /flow_runs/count` | 200 |
| 07 | Flow run details | `GET /flow_runs/{id}` | 200 |
| 08 | Task runs | `POST /task_runs/filter` | 200 |
| 09 | Logs | `POST /logs/filter` | 200 |
| 10 | Artifacts | `POST /artifacts/latest/filter` | 200 |
| 11 | Trigger a run | `POST /deployments/{id}/create_flow_run` | 201 |
| 12 | Unknown deployment | `GET /deployments/0000…` | 404 |
| 13 | Invalid body | `POST /flow_runs/filter` `{"limit":"ten"}` | 422 |
| 14 | Invalid API key | `GET /flows/name/…` | 401 |

Never paste your API key into the report or the video.

## Dataset
Kaggle – *Airline Passenger Satisfaction* (teejmahal20):
https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
103,904 train + 25,976 test = 129,880 passenger survey records, 22 features +
target. Classes: 56.6% neutral/dissatisfied, 43.4% satisfied. Only 393 missing
values (all in *Arrival Delay in Minutes*).
