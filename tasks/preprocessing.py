"""1.3 Data Pre-processing: summary statistics, missing values, imputation,
data types and normalisation."""
import pandas as pd
from prefect import task, get_run_logger
from prefect.cache_policies import NONE
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from config import (
    CATEGORICAL_COLS, CONTINUOUS_COLS, DATA_PROCESSED_DIR, NUMERIC_COLS, RATING_COLS, REPORTS_DIR, TARGET,
)
from tasks.utils import df_to_table_artifact


@task(name="summary-statistics", cache_policy=NONE)
def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    logger = get_run_logger()
    num = df[NUMERIC_COLS].describe().T
    num["median"] = df[NUMERIC_COLS].median()
    num["skew"] = df[NUMERIC_COLS].skew()
    num["kurtosis"] = df[NUMERIC_COLS].kurt()
    q1, q3 = df[NUMERIC_COLS].quantile(0.25), df[NUMERIC_COLS].quantile(0.75)
    iqr = q3 - q1
    num["iqr_outliers"] = ((df[NUMERIC_COLS] < q1 - 1.5 * iqr) | (df[NUMERIC_COLS] > q3 + 1.5 * iqr)).sum()
    num.to_csv(REPORTS_DIR / "summary_statistics_numeric.csv")

    cat = df[CATEGORICAL_COLS + [TARGET]].describe().T
    cat.to_csv(REPORTS_DIR / "summary_statistics_categorical.csv")

    logger.info("Numeric summary statistics:\n%s", num[["mean", "std", "min", "median", "max", "skew"]].round(2).to_string())
    logger.info("Categorical summary:\n%s", cat.to_string())
    df_to_table_artifact(num[["count", "mean", "std", "min", "25%", "median", "75%", "max", "skew", "iqr_outliers"]],
                         key="summary-statistics", description="Numeric summary statistics (before imputation)", round_to=3)
    return num


@task(name="check-missing-values", cache_policy=NONE)
def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    logger = get_run_logger()
    miss = pd.DataFrame({"missing_count": df.isna().sum(), "missing_pct": df.isna().mean() * 100})
    miss = miss.sort_values("missing_count", ascending=False)
    miss.to_csv(REPORTS_DIR / "missing_values.csv")
    total = int(miss.missing_count.sum())
    with_missing = miss[miss.missing_count > 0]
    logger.info("Missing values: %d cells across %d column(s)", total, len(with_missing))
    for col, row in with_missing.iterrows():
        logger.info("  %-28s %6d missing (%.3f%%)", col, row.missing_count, row.missing_pct)
    df_to_table_artifact(miss, key="missing-values", description="Missing values per column (before imputation)")
    return miss


@task(name="display-data-types", cache_policy=NONE)
def display_data_types(df: pd.DataFrame) -> pd.DataFrame:
    logger = get_run_logger()
    dtypes = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_unique": df.nunique(),
        "role": ["id" if c == "id" else "target" if c == TARGET else "categorical" if c in CATEGORICAL_COLS
                 else "continuous" if c in CONTINUOUS_COLS else "ordinal rating (0-5)" if c in RATING_COLS
                 else "metadata" for c in df.columns],
    })
    dtypes.to_csv(REPORTS_DIR / "data_types.csv")
    logger.info("Data types:\n%s", dtypes.to_string())
    logger.info("Memory usage: %.1f MB", df.memory_usage(deep=True).sum() / 1e6)
    df_to_table_artifact(dtypes, key="data-types", description="Column data types and roles")
    return dtypes


@task(name="impute-missing-values", cache_policy=NONE)
def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Median imputation for numeric columns (robust to the heavy right skew of
    delay minutes), mode imputation for categoricals."""
    logger = get_run_logger()
    out = df.copy()
    rows = []
    for col in NUMERIC_COLS:
        n = int(out[col].isna().sum())
        if n:
            fill = out[col].median()
            out[col] = out[col].fillna(fill)
            rows.append({"column": col, "strategy": "median", "fill_value": float(fill), "imputed": n})
            logger.info("Imputed %d missing values in '%s' with median=%.1f (mean was %.2f, skew %.1f)",
                        n, col, fill, df[col].mean(), df[col].skew())
    for col in CATEGORICAL_COLS:
        n = int(out[col].isna().sum())
        if n:
            fill = out[col].mode()[0]
            out[col] = out[col].fillna(fill)
            rows.append({"column": col, "strategy": "mode", "fill_value": fill, "imputed": n})
    remaining = int(out.isna().sum().sum())
    logger.info("Missing values remaining after imputation: %d", remaining)
    if rows:
        df_to_table_artifact(pd.DataFrame(rows).set_index("column"), key="imputation-log",
                             description="Imputation applied in this run")
    out.to_csv(DATA_PROCESSED_DIR / "airline_clean.csv", index=False)
    return out


@task(name="normalize-data", cache_policy=NONE)
def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    """Min-Max scaling to [0, 1] for all numeric features, plus a Z-score
    (StandardScaler) version saved for distance-based / linear models."""
    logger = get_run_logger()
    minmax = df.copy()
    minmax[NUMERIC_COLS] = MinMaxScaler().fit_transform(df[NUMERIC_COLS])
    zscore = df.copy()
    zscore[NUMERIC_COLS] = StandardScaler().fit_transform(df[NUMERIC_COLS])

    minmax.to_csv(DATA_PROCESSED_DIR / "airline_normalized_minmax.csv", index=False)
    zscore.to_csv(DATA_PROCESSED_DIR / "airline_standardized_zscore.csv", index=False)

    compare = pd.DataFrame({
        "raw_min": df[CONTINUOUS_COLS].min(), "raw_max": df[CONTINUOUS_COLS].max(),
        "raw_mean": df[CONTINUOUS_COLS].mean(),
        "minmax_min": minmax[CONTINUOUS_COLS].min(), "minmax_max": minmax[CONTINUOUS_COLS].max(),
        "zscore_mean": zscore[CONTINUOUS_COLS].mean(), "zscore_std": zscore[CONTINUOUS_COLS].std(),
    })
    compare.to_csv(REPORTS_DIR / "normalization_check.csv")
    logger.info("Normalisation check (continuous columns):\n%s", compare.round(3).to_string())
    df_to_table_artifact(compare, key="normalization-check", description="Before vs after Min-Max and Z-score scaling", round_to=3)
    return minmax
