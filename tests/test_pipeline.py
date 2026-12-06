"""Unit tests for the transformation logic (run in CI on every push / PR).

Task functions are called through `.fn` so they run as plain Python without
needing a Prefect server.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from prefect.logging import disable_run_logger

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import CONTINUOUS_COLS, NUMERIC_COLS, RATING_COLS  # noqa: E402
from tasks.eda import binning, encoding  # noqa: E402
from tasks.preprocessing import impute_missing_values, normalize_data  # noqa: E402
from tasks.utils import snake  # noqa: E402


@pytest.fixture
def sample_df():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "id": range(n),
        "gender": rng.choice(["Male", "Female"], n),
        "customer_type": rng.choice(["Loyal Customer", "disloyal Customer"], n),
        "type_of_travel": rng.choice(["Business travel", "Personal Travel"], n),
        "travel_class": rng.choice(["Business", "Eco", "Eco Plus"], n),
        "age": rng.integers(7, 85, n),
        "flight_distance": rng.integers(31, 4983, n),
        "departure_delay_in_minutes": rng.integers(0, 300, n),
        "arrival_delay_in_minutes": rng.integers(0, 300, n).astype(float),
        "satisfaction": rng.choice(["satisfied", "neutral or dissatisfied"], n),
        "source_split": "train",
    })
    for c in RATING_COLS:
        df[c] = rng.integers(0, 6, n)
    df.loc[:9, "arrival_delay_in_minutes"] = np.nan
    return df


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    """Never overwrite the real data/processed or outputs/reports during tests."""
    for mod in ("tasks.preprocessing", "tasks.eda"):
        monkeypatch.setattr(f"{mod}.DATA_PROCESSED_DIR", tmp_path)
        monkeypatch.setattr(f"{mod}.REPORTS_DIR", tmp_path)


def test_snake_case():
    assert snake("Departure/Arrival time convenient") == "departure_arrival_time_convenient"
    assert snake("Inflight wifi service") == "inflight_wifi_service"


def test_imputation_removes_all_missing(sample_df, monkeypatch):
    monkeypatch.setattr("tasks.preprocessing.df_to_table_artifact", lambda *a, **k: None)
    with disable_run_logger():
        out = impute_missing_values.fn(sample_df)
    assert out.isna().sum().sum() == 0
    assert out.loc[0, "arrival_delay_in_minutes"] == sample_df["arrival_delay_in_minutes"].median()


def test_minmax_normalisation_range(sample_df, monkeypatch):
    monkeypatch.setattr("tasks.preprocessing.df_to_table_artifact", lambda *a, **k: None)
    with disable_run_logger():
        out = normalize_data.fn(sample_df.fillna(0))
    assert out[NUMERIC_COLS].min().min() >= -1e-9 and out[NUMERIC_COLS].max().max() <= 1 + 1e-9


def test_binning_and_encoding(sample_df, monkeypatch):
    monkeypatch.setattr("tasks.eda.df_to_table_artifact", lambda *a, **k: None)
    with disable_run_logger():
        binned = binning.fn(sample_df.fillna(0))
        enc = encoding.fn(binned)
    assert binned["age_group"].notna().all()
    assert set(enc["satisfied"].unique()) <= {0, 1}
    assert {"class_Business", "class_Eco", "class_Eco Plus"} <= set(enc.columns)
    assert enc.select_dtypes(exclude="number").columns.tolist() == ["source_split"]
    assert all(c in enc for c in CONTINUOUS_COLS)
