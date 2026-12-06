"""1.2 Data Ingestion + data-contract quality gates."""
import time

import pandas as pd
from prefect import task, get_run_logger
from prefect.cache_policies import NONE

from config import (
    ALLOWED_VALUES, DATA_RAW_DIR, EXPECTED_COLUMNS, ID_COLUMN, KAGGLE_DATASET,
    MAX_NULL_FRACTION, MIN_EXPECTED_ROWS, NUMERIC_COLS, RAW_FILES, RATING_COLS, TARGET,
)
from tasks.utils import df_to_table_artifact, snake


def _download_from_kaggle(logger) -> None:
    """Fallback: pull the dataset from Kaggle when the raw files are not present."""
    import shutil
    import kagglehub  # optional dependency, needs ~/.kaggle/kaggle.json or KAGGLE_* env vars

    path = kagglehub.dataset_download(KAGGLE_DATASET)
    for f in RAW_FILES:
        shutil.copy(f"{path}/{f}", DATA_RAW_DIR / f)
    logger.info("Downloaded %s from Kaggle into %s", KAGGLE_DATASET, DATA_RAW_DIR)


@task(name="ingest-data", retries=2, retry_delay_seconds=10, cache_policy=NONE)
def ingest_data() -> pd.DataFrame:
    """Read train.csv + test.csv, standardise column names and tag the source split."""
    logger = get_run_logger()
    start = time.perf_counter()

    if not all((DATA_RAW_DIR / f).exists() for f in RAW_FILES):
        logger.warning("Raw files missing in %s - trying Kaggle download", DATA_RAW_DIR)
        _download_from_kaggle(logger)

    frames = []
    for f in RAW_FILES:
        part = pd.read_csv(DATA_RAW_DIR / f)
        part["source_split"] = f.replace(".csv", "")
        logger.info("Loaded %-9s -> %s rows x %s cols", f, f"{len(part):,}", part.shape[1])
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)

    # Drop the pandas index column that ships with the Kaggle CSVs
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df.columns = [snake(c) for c in df.columns]
    df = df.rename(columns={"class": "travel_class"})

    logger.info(
        "Ingestion complete: %s rows x %s cols in %.2fs",
        f"{len(df):,}", df.shape[1], time.perf_counter() - start,
    )
    return df


@task(name="validate-data-contract", cache_policy=NONE)
def validate_data(df: pd.DataFrame) -> dict:
    """Quality gates from the DataOps lecture: schema, volume, completeness,
    validity, uniqueness. Hard failures stop the run (fail fast)."""
    logger = get_run_logger()
    checks = []

    def add(name, passed, detail, severity="error"):
        checks.append({"check": name, "status": "PASS" if passed else ("FAIL" if severity == "error" else "WARN"), "detail": detail})
        log = logger.info if passed else (logger.error if severity == "error" else logger.warning)
        log("[quality-gate] %-28s %s - %s", name, "PASS" if passed else "NOT PASSED", detail)

    missing_cols = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    add("schema: required columns", not missing_cols, f"missing={missing_cols or 'none'}")

    numeric_ok = all(pd.api.types.is_numeric_dtype(df[c]) for c in NUMERIC_COLS if c in df)
    add("schema: numeric dtypes", numeric_ok, f"{len(NUMERIC_COLS)} numeric columns checked")

    add("volume: row count", len(df) >= MIN_EXPECTED_ROWS, f"{len(df):,} rows (min {MIN_EXPECTED_ROWS:,})")

    null_frac = df.isna().mean()
    worst = null_frac.idxmax()
    add("completeness: null ratio", null_frac.max() <= MAX_NULL_FRACTION,
        f"worst column '{worst}' = {null_frac.max():.4%} (max {MAX_NULL_FRACTION:.0%})")

    bad_values = {c: sorted(set(df[c].dropna().unique()) - allowed) for c, allowed in ALLOWED_VALUES.items()}
    bad_values = {c: v for c, v in bad_values.items() if v}
    add("validity: categorical domain", not bad_values, f"unexpected={bad_values or 'none'}")

    rating_ok = df[RATING_COLS].stack().between(0, 5).all()
    add("validity: ratings within 0-5", bool(rating_ok), "14 survey rating columns")

    neg = int((df[["age", "flight_distance", "departure_delay_in_minutes"]] < 0).sum().sum())
    add("validity: non-negative values", neg == 0, f"{neg} negative values")

    dup_ids = int(df[ID_COLUMN].duplicated().sum())
    add("uniqueness: passenger id", dup_ids == 0, f"{dup_ids} duplicate ids")

    dup_rows = int(df.drop(columns=[ID_COLUMN, "source_split"]).duplicated().sum())
    add("uniqueness: duplicate records", dup_rows == 0, f"{dup_rows} fully duplicated records", severity="warn")

    balance = df[TARGET].value_counts(normalize=True)
    add("balance: target classes", balance.min() >= 0.3,
        ", ".join(f"{k}={v:.1%}" for k, v in balance.items()), severity="warn")

    report = pd.DataFrame(checks).set_index("check")
    df_to_table_artifact(report, key="data-quality-gates", description="Data-contract quality gates for this run")

    failures = report[report.status == "FAIL"]
    if not failures.empty:
        raise ValueError(f"Data quality gate failed: {failures.index.tolist()}")
    logger.info("All %d quality gates evaluated, %d hard failures", len(report), len(failures))
    return {"rows": len(df), "columns": df.shape[1], "checks": len(report),
            "warnings": int((report.status == "WARN").sum())}
