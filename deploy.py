"""Create the Prefect deployment and run it every 2 minutes (requirement 1.5).

Usage (after `prefect cloud login`):
    python deploy.py

`serve()` registers the deployment "airline-satisfaction-dataops-pipeline/airline-satisfaction-every-2-min"
in your Prefect Cloud workspace with a 120-second interval schedule and keeps a
lightweight process running that picks up and executes each scheduled run.
Every run, its task states and all log lines appear on the Prefect Cloud
dashboard. Stop with Ctrl+C (the schedule pauses while nothing is serving).
"""
from datetime import timedelta

from config import DEPLOYMENT_NAME, SCHEDULE_INTERVAL_SECONDS
from flows.main_flow import airline_satisfaction_pipeline

if __name__ == "__main__":
    airline_satisfaction_pipeline.serve(
        name=DEPLOYMENT_NAME,
        interval=timedelta(seconds=SCHEDULE_INTERVAL_SECONDS),
        tags=["assignment-1", "dataops", "airline-satisfaction"],
        description="Ingest -> quality gates -> pre-processing -> EDA -> monitoring, every 2 minutes.",
        version="1.0.0",
    )
