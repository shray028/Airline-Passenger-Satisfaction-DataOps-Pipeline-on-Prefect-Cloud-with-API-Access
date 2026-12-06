"""1.5 DataOps: Prefect flows that automate pre-processing (1.3) and EDA (1.4).

    airline-satisfaction-dataops-pipeline     (parent flow, scheduled every 2 min)
    |-- ingest-data, validate-data-contract   (ingestion + quality gates)
    |-- preprocessing-flow                    (sub-flow, activity 1.3)
    |-- eda-flow                              (sub-flow, activity 1.4)
    `-- publish-run-report, run history       (monitoring)

Run once locally:   python -m flows.main_flow
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))  # make project root importable

import pandas as pd
from prefect import flow, get_run_logger
from prefect.runtime import flow_run

from config import FLOW_NAME, POSITIVE_CLASS, REPORTS_DIR, TARGET
from tasks.eda import (baseline_model, binning, categorical_association, correlation_analysis, encoding,
                       feature_importance)
from tasks.ingestion import ingest_data, validate_data
from tasks.preprocessing import (check_missing_values, display_data_types, impute_missing_values, normalize_data,
                                 summary_statistics)
from tasks.utils import df_to_table_artifact, setup_file_logging
from tasks.visualization import bivariate_plots, publish_run_report, univariate_plots

setup_file_logging()


@flow(name="preprocessing-flow", log_prints=True)
def preprocessing_flow(df: pd.DataFrame) -> dict:
    """Activity 1.3 - summary statistics, missing values, imputation, dtypes, normalisation."""
    logger = get_run_logger()
    logger.info("Starting pre-processing on %s rows", f"{len(df):,}")
    stats = summary_statistics(df)
    missing = check_missing_values(df)
    dtypes = display_data_types(df)
    clean = impute_missing_values(df)
    normalized = normalize_data(clean)
    return {"clean": clean, "normalized": normalized, "stats": stats, "missing": missing, "dtypes": dtypes}


@flow(name="eda-flow", log_prints=True)
def eda_flow(clean: pd.DataFrame) -> dict:
    """Activity 1.4 - correlation, associations, binning, encoding, feature importance, charts."""
    logger = get_run_logger()
    logger.info("Starting EDA on %s rows", f"{len(clean):,}")
    uni = univariate_plots(clean)
    corr = correlation_analysis(clean)
    assoc = categorical_association(clean)
    binned = binning(clean)
    encoded = encoding(binned)
    importance = feature_importance(encoded)
    model = baseline_model(encoded)
    bi = bivariate_plots(binned, corr, REPORTS_DIR / "cramers_v_matrix.csv", importance)
    return {"corr": corr, "assoc": assoc, "importance": importance, "model": model, "plots": uni + bi}


def _append_run_history(row: dict) -> pd.DataFrame:
    """Monitoring: keep one row per run so trends (volume, duration) are visible."""
    path = REPORTS_DIR / "run_history.csv"
    hist = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True) if path.exists() \
        else pd.DataFrame([row])
    hist.tail(500).to_csv(path, index=False)
    return hist


@flow(name=FLOW_NAME, log_prints=True)
def airline_satisfaction_pipeline() -> dict:
    """Parent DataOps flow: ingestion -> quality gates -> pre-processing -> EDA -> monitoring."""
    logger = get_run_logger()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    logger.info("=== Pipeline run %s started at %s ===", flow_run.get_name() or "local", started.isoformat())

    raw = ingest_data()
    quality = validate_data(raw)
    pre = preprocessing_flow(raw)
    eda = eda_flow(pre["clean"])

    duration = time.perf_counter() - t0
    pb = eda["corr"]["target_corr"]["point_biserial_r"]
    metrics = {
        "started_at": started.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "duration_s": duration,
        "rows": quality["rows"], "columns": quality["columns"], "checks": quality["checks"],
        "warnings": quality["warnings"],
        "missing_before": int(raw.isna().sum().sum()),
        "missing_after": int(pre["clean"].isna().sum().sum()),
        "satisfied_share": float((pre["clean"][TARGET] == POSITIVE_CLASS).mean()),
        "top_features": list(eda["importance"]["rf_importance"].head(5).items()),
        "top_correlations": list(pb.head(5).items()),
        "rf_accuracy": float(eda["model"].loc["random_forest", "accuracy"]),
        "rf_auc": float(eda["model"].loc["random_forest", "roc_auc"]),
        "lr_accuracy": float(eda["model"].loc["logistic_regression", "accuracy"]),
        "n_plots": len(eda["plots"]),
    }
    publish_run_report(metrics)

    hist = _append_run_history({
        "flow_run": flow_run.get_name() or "local", "started_at": metrics["started_at"],
        "duration_s": round(duration, 2), "rows": metrics["rows"], "missing_before": metrics["missing_before"],
        "missing_after": metrics["missing_after"], "quality_warnings": metrics["warnings"],
        "rf_accuracy": round(metrics["rf_accuracy"], 4), "status": "Completed",
    })
    df_to_table_artifact(hist.tail(20).set_index("started_at"), key="pipeline-run-history",
                         description="Last 20 pipeline runs (monitoring)")
    logger.info("=== Pipeline completed in %.1fs | rows=%s | plots=%d | RF accuracy=%.4f ===",
                duration, f"{metrics['rows']:,}", metrics["n_plots"], metrics["rf_accuracy"])
    return {k: v for k, v in metrics.items() if k not in ("top_features", "top_correlations")}


if __name__ == "__main__":
    airline_satisfaction_pipeline()
