
from pathlib import Path


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "SpotifyFeatures.csv"

CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "spotify_clean.csv"

DATA_DICTIONARY_PATH = (
    ROOT_DIR / "data" / "processed" / "data_dictionary.csv"
)

CLEANING_REPORT_PATH = (
    ROOT_DIR / "data" / "processed" / "cleaning_report.json"
)

FIGURES_DIR = ROOT_DIR / "reports" / "figures"
METRICS_DIR = ROOT_DIR / "reports" / "metrics"
PREDICTIONS_DIR = ROOT_DIR / "reports" / "predictions"


# =========================================================
# 2. SAVED MODEL PATHS
# =========================================================

CLASSIFICATION_MODEL_PATH = (
    ROOT_DIR / "models" / "classification" / "best_classifier.joblib"
)

REGRESSION_MODEL_PATH = (
    ROOT_DIR / "models" / "regression" / "best_regressor.joblib"
)

CLUSTER_MODEL_PATH = (
    ROOT_DIR / "models" / "clustering" / "kmeans.joblib"
)


# =========================================================
# 3. AUDIO FEATURES
# =========================================================

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
]


# =========================================================
# 4. CATEGORICAL FEATURES
# =========================================================

CATEGORICAL_FEATURES = [
    "genre",
    "key",
    "mode",
    "time_signature",
]


# =========================================================
# 5. METADATA
# =========================================================

METADATA_COLUMNS = [
    "track_id",
    "track_name",
    "artist_name",
]


# =========================================================
# 6. TARGET VARIABLES
# =========================================================

REGRESSION_TARGET = "popularity"
CLASSIFICATION_TARGET = "popularity_class"
CLASSIFICATION_THRESHOLD = 60


# =========================================================
# 7. FEATURE CONFIGURATIONS
# =========================================================

FEATURE_CONFIGURATIONS = {
    "audio_only": AUDIO_FEATURES,
    "audio_categorical": [
        *AUDIO_FEATURES,
        *CATEGORICAL_FEATURES,
    ],
}


# =========================================================
# 8. EXPERIMENT CONFIGURATION
# =========================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5


# =========================================================
# 9. OUTPUT DIRECTORIES
# =========================================================

OUTPUT_DIRECTORIES = [
    CLEAN_DATA_PATH.parent,
    FIGURES_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    CLASSIFICATION_MODEL_PATH.parent,
    REGRESSION_MODEL_PATH.parent,
    CLUSTER_MODEL_PATH.parent,
]
