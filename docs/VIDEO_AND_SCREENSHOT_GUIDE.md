# Video script and screenshot checklist

The report has 18 yellow **INSERT SCREENSHOT S1-S18** boxes. Capture them while
recording the video. Replace each yellow box with the image (keep the caption below it).

## Before recording (about 15 minutes)
1. `source .venv/bin/activate` → `prefect cloud login` (done once).
2. `python deploy.py` and leave it running for **at least 10 minutes**, so the Runs page shows 5+ runs 2 minutes apart.
3. Create a Prefect Cloud API key and fill in the Postman environment (account_id, workspace_id, api_key).
4. Hide the API key everywhere: don't show the Postman environment values or `prefect config view` with the key on screen.

## Video (about 8-12 minutes, every member can present their part)
| Time | Who | Show | Say |
|---|---|---|---|
| 0:00 | M1 | Title slide / report page 1 | Group, business problem: what drives airline passenger satisfaction |
| 0:45 | M1 | Kaggle page, `data/raw`, `tasks/ingestion.py` | Dataset (129,880 rows, balanced 57/43, 393 missing), ingestion and the 10 quality gates |
| 2:00 | M2 | `tasks/preprocessing.py`, outputs/reports CSVs | Summary stats, missing values, median imputation, dtypes, Min-Max + Z-score |
| 3:30 | M3 | `tasks/eda.py`, outputs/plots | Correlation, chi-square/Cramér's V, binning, encoding, feature importance, charts and key insights |
| 5:30 | M4 | `flows/main_flow.py`, `deploy.py`, terminal running deploy.py **(S1)** | Flows, sub-flows, tasks; deployment with 120-second interval |
| 6:30 | M4 | Prefect Cloud: Deployments **(S2)** → Runs **(S3)** → Dashboard **(S4)** → a run's Graph **(S5)** → Logs **(S6)** → Artifacts **(S7)** | Runs every 2 minutes, all logged and monitored on the Cloud dashboard |
| 8:30 | M4 | `python api/prefect_api_client.py` **(S8-S10)** | Built-in REST API: 6 application details, status-code summary |
| 9:30 | M4 | Postman requests 01, 03, 05, 08, 10, 11 **(S11-S16)**, negatives 12-14 **(S17)**, Collection Runner **(S18)** | Requests/responses, 200/201/404/422/401 verified with tests |
| 11:00 | All | Report section 6 | Business insights and conclusion |

## After recording
- Stop deploy.py (Ctrl+C) and **pause the schedule** in Prefect Cloud (Deployments → toggle) so runs don't pile up as "Late".
- Upload the video to Google Drive, set link sharing to "Anyone with the link", and paste the link on the report's title page.
- Fill in the group ID, names, IDs and contribution table; rename the file to `<groupid>.docx`; also export to PDF if needed.
- In §4.3 replace the sample response with the real one copied from Postman (request 03) and delete the italic note.
