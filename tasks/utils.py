"""Shared helpers: file logging + Prefect artifacts that appear on the Cloud dashboard."""
import logging
from logging.handlers import RotatingFileHandler

import pandas as pd
from prefect.artifacts import create_markdown_artifact, create_table_artifact

from config import LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_file_logging() -> None:
    """Mirror every Prefect flow/task log line into logs/pipeline.log.

    Prefect already ships the same lines to the Prefect Cloud dashboard; the
    local file gives a durable audit trail that survives Cloud log retention.
    """
    handler_name = "pipeline-file-handler"
    for logger_name in ("prefect.flow_runs", "prefect.task_runs"):
        lg = logging.getLogger(logger_name)
        if any(getattr(h, "name", "") == handler_name for h in lg.handlers):
            continue
        fh = RotatingFileHandler(LOGS_DIR / "pipeline.log", maxBytes=5_000_000, backupCount=3)
        fh.set_name(handler_name)
        fh.setFormatter(logging.Formatter(_LOG_FORMAT))
        fh.setLevel(logging.INFO)
        lg.addHandler(fh)


def snake(name: str) -> str:
    """'Departure/Arrival time convenient' -> 'departure_arrival_time_convenient'."""
    out = "".join(c.lower() if c.isalnum() else "_" for c in name.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def df_to_table_artifact(df: pd.DataFrame, key: str, description: str, round_to: int = 4) -> None:
    """Publish a DataFrame as a Prefect table artifact (visible under Artifacts in the UI)."""
    clean = df.copy()
    clean = clean.round(round_to) if hasattr(clean, "round") else clean
    clean = clean.reset_index()
    clean.columns = [str(c) for c in clean.columns]
    records = clean.astype(object).where(pd.notna(clean), None).to_dict(orient="records")
    # Artifacts must be JSON serialisable: cast numpy scalars to python types
    records = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in records]
    create_table_artifact(key=key, table=records, description=description)


def md_artifact(key: str, markdown: str, description: str) -> None:
    create_markdown_artifact(key=key, markdown=markdown, description=description)
