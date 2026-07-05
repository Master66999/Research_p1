import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Online Retail.xlsx"
MODEL_DIR = BASE_DIR / "models" / "saved"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Database configuration
# If POSTGRES_URL environment variable is set, use it. Otherwise, fall back to a local SQLite database.
DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    f"sqlite:///{BASE_DIR}/reacher.db"
)

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", 
    f"sqlite:///{BASE_DIR}/mlflow.db"
)

# Drift and Retraining Thresholds
RETRAIN_THRESHOLD_AUC = 0.85
RETRAIN_THRESHOLD_PSI = 0.25

# Observation and Target Windows
# Dataset spans Dec 2010 to Dec 2011
CUTOFF_DATE = "2011-10-01"

# Weights initial configuration
INITIAL_XGB_WEIGHT = 0.5
INITIAL_LGBM_WEIGHT = 0.5
