"""Sub-objective 2: retrieve and display application details through Prefect
Cloud's built-in REST API (3.1, 3.2) and verify HTTP status codes (3.3).

Credentials are read from the active Prefect profile (set by `prefect cloud login`)
or from the PREFECT_API_URL / PREFECT_API_KEY environment variables - never
hard-coded.

    python api/prefect_api_client.py

Every response is also saved as JSON under outputs/api_responses/ for the report.
"""
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from config import DEPLOYMENT_NAME, FLOW_NAME  # noqa: E402

OUT = ROOT / "outputs" / "api_responses"
OUT.mkdir(parents=True, exist_ok=True)


def _settings():
    url = os.getenv("PREFECT_API_URL")
    key = os.getenv("PREFECT_API_KEY")
    if not url:
        try:  # fall back to the active Prefect profile written by `prefect cloud login`
            from prefect.settings import PREFECT_API_KEY, PREFECT_API_URL
            url, key = PREFECT_API_URL.value(), key or (PREFECT_API_KEY.value() or None)
            if hasattr(key, "get_secret_value"):
                key = key.get_secret_value()
        except Exception:
            pass
    if not url:
        sys.exit("PREFECT_API_URL is not set. Run `prefect cloud login` first.")
    return url.rstrip("/"), key


API_URL, API_KEY = _settings()
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = f"Bearer {API_KEY}"

results = []  # (name, method, endpoint, expected, actual)


def call(name, method, endpoint, expected=200, body=None, headers=None):
    url = f"{API_URL}/{endpoint.lstrip('/')}"
    r = requests.request(method, url, headers=headers or HEADERS, json=body, timeout=30)
    ok = r.status_code == expected
    results.append((name, method, endpoint, expected, r.status_code, ok, r.elapsed.total_seconds() * 1000))
    try:
        payload = r.json()
    except ValueError:
        payload = r.text
    (OUT / f"{name}.json").write_text(json.dumps(
        {"request": {"method": method, "url": url.replace(API_KEY or "#", "***"), "body": body},
         "response": {"status_code": r.status_code, "body": payload}}, indent=2, default=str))
    return r.status_code, payload


def fmt_time(ts):
    if not ts:
        return "-"
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M:%S %Z")


def banner(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main():
    print(f"Prefect API: {API_URL}")

    # ---- 1. Flow details -----------------------------------------------------
    banner("1. FLOW DETAILS  (GET /flows/name/{flow_name})")
    code, flow = call("01_flow_by_name", "GET", f"flows/name/{FLOW_NAME}")
    if code != 200:
        sys.exit(f"Flow '{FLOW_NAME}' not found ({code}). Run the pipeline / deploy.py first.")
    print(f"Flow name : {flow['name']}\nFlow ID   : {flow['id']}\nCreated   : {fmt_time(flow['created'])}"
          f"\nTags      : {flow.get('tags')}")
    code, flows = call("02_flows_filter", "POST", "flows/filter", body={"limit": 10})
    print(f"All flows in workspace ({len(flows)}): {[f['name'] for f in flows]}")

    # ---- 2. Deployment details -------------------------------------------------
    banner("2. DEPLOYMENT DETAILS  (GET /deployments/name/{flow}/{deployment})")
    code, dep = call("03_deployment_by_name", "GET", f"deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}")
    if code == 200:
        sched = [s.get("schedule") for s in dep.get("schedules", [])]
        print(f"Deployment     : {dep['name']}\nDeployment ID  : {dep['id']}\nVersion        : {dep.get('version')}"
              f"\nStatus         : {dep.get('status')}\nPaused         : {dep.get('paused')}"
              f"\nSchedule(s)    : {sched}\nTags           : {dep.get('tags')}\nCreated        : {fmt_time(dep['created'])}"
              f"\nLast updated   : {fmt_time(dep['updated'])}\nEntrypoint     : {dep.get('entrypoint')}")
        call("04_deployment_by_id", "GET", f"deployments/{dep['id']}")
    else:
        dep = None
        print(f"Deployment not found ({code}) - start `python deploy.py` to create it.")

    # ---- 3. Flow-run history ---------------------------------------------------
    banner("3. FLOW RUN HISTORY  (POST /flow_runs/filter)")
    executed = {"state": {"type": {"not_any_": ["SCHEDULED", "PENDING"]}}}
    body = {"flows": {"id": {"any_": [flow["id"]]}}, "flow_runs": executed, "sort": "START_TIME_DESC", "limit": 10}
    code, runs = call("05_flow_runs_filter", "POST", "flow_runs/filter", body=body)
    print(f"{'Run name':<24}{'State':<12}{'Start time':<26}{'Duration (s)':>12}")
    for r in runs:
        print(f"{r['name']:<24}{r['state_name']:<12}{fmt_time(r.get('start_time')):<26}"
              f"{(r.get('total_run_time') or 0):>12.1f}")
    def count(name, types):
        return call(name, "POST", "flow_runs/count", body={
            "flows": {"id": {"any_": [flow["id"]]}}, "flow_runs": {"state": {"type": {"any_": types}}}})[1]
    done = count("06_flow_runs_count_completed", ["COMPLETED"])
    finished = count("07_flow_runs_count_finished", ["COMPLETED", "FAILED", "CRASHED", "CANCELLED"])
    upcoming = count("07b_flow_runs_count_scheduled", ["SCHEDULED"])
    print(f"Finished runs: {finished}  |  Completed: {done}  |  Success rate: {done / max(finished, 1):.1%}"
          f"  |  Upcoming scheduled runs: {upcoming}")

    # ---- 4. Task runs of the latest completed run ------------------------------
    latest = next((r for r in runs if r["state_type"] == "COMPLETED"), runs[0] if runs else None)
    if latest:
        banner(f"4. TASK RUNS OF LATEST RUN '{latest['name']}'  (POST /task_runs/filter)")
        call("08_flow_run_by_id", "GET", f"flow_runs/{latest['id']}")
        code, sub = call("09_subflow_runs", "POST", "flow_runs/filter", body={
            "flow_runs": {"parent_flow_run_id": {"any_": [latest["id"]]}}, "limit": 50})
        run_ids = [latest["id"]] + [s["id"] for s in sub] if code == 200 else [latest["id"]]
        # sub-flows are attached via a parent task run: include their task runs too
        code, tasks = call("10_task_runs_filter", "POST", "task_runs/filter", body={
            "flow_runs": {"id": {"any_": run_ids}}, "sort": "EXPECTED_START_TIME_ASC", "limit": 100})
        print(f"{'Task':<42}{'State':<12}{'Duration (s)':>12}")
        for t in tasks:
            print(f"{t['name']:<42}{t['state_name']:<12}{(t.get('total_run_time') or 0):>12.2f}")

        # ---- 5. Logs ---------------------------------------------------------
        banner("5. RUN LOGS  (POST /logs/filter)")
        code, logs = call("11_logs_filter", "POST", "logs/filter", body={
            "logs": {"flow_run_id": {"any_": run_ids}, "level": {"ge_": 20}}, "sort": "TIMESTAMP_ASC", "limit": 15})
        for lg in logs:
            print(f"{fmt_time(lg['timestamp'])} | {lg['message'][:100]}")

    # ---- 6. Artifacts (reports published by the pipeline) ----------------------
    banner("6. ARTIFACTS  (POST /artifacts/latest/filter)")
    code, arts = call("12_artifacts_latest", "POST", "artifacts/latest/filter", body={"limit": 20})
    for a in arts:
        print(f"{a['key']:<32}{a['type']:<10}{fmt_time(a.get('updated'))}")

    # ---- 7. Trigger an ad-hoc run through the API --------------------------------
    if dep and "--trigger" in sys.argv:
        banner("7. TRIGGER A RUN  (POST /deployments/{id}/create_flow_run)")
        code, new = call("13_create_flow_run", "POST", f"deployments/{dep['id']}/create_flow_run",
                         expected=201, body={"tags": ["triggered-via-api"]})
        print(f"Created flow run {new.get('name')} ({new.get('id')}) in state {new.get('state_name')}")

    # ---- 8. Negative tests: verify error status codes ---------------------------
    banner("8. NEGATIVE TESTS (status-code verification)")
    call("14_unknown_deployment_404", "GET", f"deployments/{uuid.uuid4()}", expected=404)
    call("15_invalid_body_422", "POST", "flow_runs/filter", expected=422, body={"limit": "ten"})
    if API_KEY:
        call("16_invalid_api_key_401", "GET", "flows/name/" + FLOW_NAME, expected=401,
             headers={"Authorization": "Bearer pnu_invalid_key", "Content-Type": "application/json"})

    banner("API TEST SUMMARY")
    print(f"{'Request':<32}{'Method':<8}{'Expected':>9}{'Actual':>8}{'ms':>8}  Result")
    for name, method, _, exp, act, ok, ms in results:
        print(f"{name:<32}{method:<8}{exp:>9}{act:>8}{ms:>8.0f}  {'PASS' if ok else 'FAIL'}")
    passed = sum(r[5] for r in results)
    print(f"\n{passed}/{len(results)} requests returned the expected status code. Responses saved in {OUT}")


if __name__ == "__main__":
    main()
