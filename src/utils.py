"""Shared utilities, constants, and path configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
REPORT_PATH = PROJECT_ROOT / "reports" / "research_report.md"

RANDOM_STATE = 42
TARGET = "median_house_value"
CATEGORICAL_FEATURES = ["ocean_proximity"]
NUMERICAL_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
ENGINEERED_FEATURES = [
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
]
ALL_NUMERICAL = NUMERICAL_FEATURES + ENGINEERED_FEATURES

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

CV_FOLDS = 10
CV_REPEATS = 3


def ensure_dirs() -> None:
    """Create output directories if they do not exist."""
    for directory in (MODELS_DIR, FIGURES_DIR, TABLES_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def format_metric(value: float, decimals: int = 4) -> str:
    """Format a numeric metric for display."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"
