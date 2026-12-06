"""Central configuration for the Airline Passenger Satisfaction DataOps pipeline.

All paths are resolved relative to this file so the project runs from any
working directory (VS Code terminal, Prefect worker, GitHub Actions runner).
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

# ---- Folders ---------------------------------------------------------------
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORTS_DIR = OUTPUT_DIR / "reports"
LOGS_DIR = ROOT_DIR / "logs"

for _d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, PLOTS_DIR, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Data source -----------------------------------------------------------
# Kaggle: https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction
KAGGLE_DATASET = "teejmahal20/airline-passenger-satisfaction"
RAW_FILES = ["train.csv", "test.csv"]

# ---- Data contract (schema expected after column standardisation) ----------
TARGET = "satisfaction"
POSITIVE_CLASS = "satisfied"
ID_COLUMN = "id"

CATEGORICAL_COLS = ["gender", "customer_type", "type_of_travel", "travel_class"]

CONTINUOUS_COLS = [
    "age",
    "flight_distance",
    "departure_delay_in_minutes",
    "arrival_delay_in_minutes",
]

# 14 service-quality survey ratings on a 0-5 scale (0 = "not applicable")
RATING_COLS = [
    "inflight_wifi_service",
    "departure_arrival_time_convenient",
    "ease_of_online_booking",
    "gate_location",
    "food_and_drink",
    "online_boarding",
    "seat_comfort",
    "inflight_entertainment",
    "on_board_service",
    "leg_room_service",
    "baggage_handling",
    "checkin_service",
    "inflight_service",
    "cleanliness",
]

NUMERIC_COLS = CONTINUOUS_COLS + RATING_COLS

EXPECTED_COLUMNS = [ID_COLUMN] + CATEGORICAL_COLS + NUMERIC_COLS + [TARGET, "source_split"]

ALLOWED_VALUES = {
    "gender": {"Male", "Female"},
    "customer_type": {"Loyal Customer", "disloyal Customer"},
    "type_of_travel": {"Business travel", "Personal Travel"},
    "travel_class": {"Business", "Eco", "Eco Plus"},
    TARGET: {"satisfied", "neutral or dissatisfied"},
}

# ---- Quality-gate thresholds -------------------------------------------------
MIN_EXPECTED_ROWS = 100_000          # volume check
MAX_NULL_FRACTION = 0.05             # completeness check (per column)

# ---- Misc --------------------------------------------------------------------
RANDOM_STATE = 42
EDA_SAMPLE_SIZE = 30_000             # sample used for heavy plots / feature importance
SCHEDULE_INTERVAL_SECONDS = 120      # every 2 minutes (requirement 1.5)
DEPLOYMENT_NAME = "airline-satisfaction-every-2-min"
FLOW_NAME = "airline-satisfaction-dataops-pipeline"
