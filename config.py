# ==============================================================================
# Extreme Rainfall Risk Scoring System — Configuration
# ==============================================================================
import os

# --- Project Paths ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")

# Create directories
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# --- Study Area: South India (Tamil Nadu + Kerala) ---
STATIONS = {
    "Chennai":             {"lat": 13.08, "lon": 80.27},
    "Thiruvananthapuram":  {"lat": 8.52,  "lon": 76.94},
    "Kochi":               {"lat": 9.97,  "lon": 76.27},
    "Madurai":             {"lat": 9.92,  "lon": 78.12},
    "Kozhikode":           {"lat": 11.25, "lon": 75.77},
    "Coimbatore":          {"lat": 11.00, "lon": 76.96},
}

# --- Time Period ---
START_YEAR = 2000
END_YEAR = 2023
# Full year data (not just monsoon) to capture NE monsoon for TN
START_DATE = f"{START_YEAR}-01-01"
END_DATE = f"{END_YEAR}-12-31"

# --- Features ---
CAUSATIVE_FEATURES = [
    "rainfall_mm",
    "rain_3day",          # 3-day antecedent rainfall
    "rain_7day",          # 7-day antecedent rainfall
    "relative_humidity",
    "sst_anomaly",        # derived from ENSO ONI
    "enso_oni",
    "surface_pressure",
    "wind_speed",
    "dewpoint_temp",
    "soil_moisture",
]

TARGET_COL = "rainfall_mm"
EXTREME_THRESHOLD_PERCENTILE = 95  # >95th percentile = extreme

# --- RSI (Risk Score Index) Thresholds ---
RSI_LEVELS = {
    "Low":      (0, 25),
    "Moderate": (26, 50),
    "High":     (51, 75),
    "Critical": (76, 100),
}

RSI_PREVENTION = {
    "Low":      "Routine monitoring, standard drainage maintenance",
    "Moderate": "Early warnings via SMS/radio, drain and canal inspections",
    "High":     "Evacuation readiness, deploy flood barriers, open relief shelters",
    "Critical": "Immediate evacuation, full disaster response activation, military/NDRF deployment",
}

# --- BiLSTM Hyperparameters ---
LOOKBACK_WINDOW = 30   # 30-day sequence
BILSTM_UNITS_1 = 128
BILSTM_UNITS_2 = 64
DROPOUT_RATE = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 100
PATIENCE = 15          # Early stopping patience

# --- XGBoost Hyperparameters ---
XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
}

# --- Train/Val/Test Split ---
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# --- Random Seed ---
RANDOM_SEED = 42

# --- Figure Settings ---
FIG_DPI = 300
FIG_FORMAT = "png"
