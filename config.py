"""
config.py - Hyperparameters, constants, and paths for Genre Classification.
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_PATH = os.path.join(DATA_DIR, "gtzan_features.csv")
RESULTS_PATH = os.path.join(RESULTS_DIR, "classification_results.json")

# ── Genres ───────────────────────────────────────────────────────────────────
GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]
N_GENRES = len(GENRES)
N_SAMPLES_PER_GENRE = 100
N_TOTAL = N_GENRES * N_SAMPLES_PER_GENRE

# ── Randomness ───────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 3

# ── Genre fingerprints (means for synthetic data) ───────────────────────────
# Each value: (mean, std) for the feature within that genre.
# We define deviations from a global baseline so each genre is distinguishable.
GENRE_FINGERPRINTS = {
    "classical": {
        "tempo": (75, 12), "spectral_contrast": (28, 5),
        "spectral_centroid": (2200, 400), "rms_energy": (0.08, 0.02),
        "chroma_base": (0.7, 0.15), "zero_crossing_rate": (0.04, 0.01),
    },
    "metal": {
        "tempo": (140, 18), "spectral_contrast": (22, 6),
        "spectral_centroid": (5500, 800), "rms_energy": (0.28, 0.06),
        "chroma_base": (0.25, 0.1), "zero_crossing_rate": (0.14, 0.03),
    },
    "jazz": {
        "tempo": (110, 25), "spectral_contrast": (20, 4),
        "spectral_centroid": (3000, 600), "rms_energy": (0.12, 0.04),
        "chroma_base": (0.55, 0.2), "zero_crossing_rate": (0.08, 0.02),
    },
    "blues": {
        "tempo": (95, 15), "spectral_contrast": (18, 4),
        "spectral_centroid": (3500, 500), "rms_energy": (0.14, 0.04),
        "chroma_base": (0.45, 0.15), "zero_crossing_rate": (0.09, 0.02),
    },
    "country": {
        "tempo": (115, 14), "spectral_contrast": (19, 4),
        "spectral_centroid": (3800, 550), "rms_energy": (0.15, 0.04),
        "chroma_base": (0.5, 0.12), "zero_crossing_rate": (0.08, 0.02),
    },
    "disco": {
        "tempo": (120, 10), "spectral_contrast": (15, 3),
        "spectral_centroid": (4500, 600), "rms_energy": (0.20, 0.05),
        "chroma_base": (0.4, 0.1), "zero_crossing_rate": (0.11, 0.03),
    },
    "hiphop": {
        "tempo": (90, 12), "spectral_contrast": (16, 4),
        "spectral_centroid": (4000, 700), "rms_energy": (0.22, 0.05),
        "chroma_base": (0.3, 0.12), "zero_crossing_rate": (0.12, 0.03),
    },
    "pop": {
        "tempo": (118, 12), "spectral_contrast": (14, 3),
        "spectral_centroid": (4200, 500), "rms_energy": (0.18, 0.04),
        "chroma_base": (0.45, 0.1), "zero_crossing_rate": (0.10, 0.02),
    },
    "reggae": {
        "tempo": (80, 10), "spectral_contrast": (17, 4),
        "spectral_centroid": (3200, 500), "rms_energy": (0.13, 0.03),
        "chroma_base": (0.42, 0.12), "zero_crossing_rate": (0.07, 0.02),
    },
    "rock": {
        "tempo": (130, 16), "spectral_contrast": (21, 5),
        "spectral_centroid": (4800, 700), "rms_energy": (0.24, 0.05),
        "chroma_base": (0.3, 0.1), "zero_crossing_rate": (0.13, 0.03),
    },
}

# ── Model hyperparameters ────────────────────────────────────────────────────
MODEL_PARAMS = {
    "Logistic Regression": {
        "max_iter": 1000,
        "C": 1.0,
        "solver": "lbfgs",
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    },
    "Gradient Boosting": {
        "n_estimators": 50,
        "learning_rate": 0.15,
        "max_depth": 4,
        "random_state": RANDOM_SEED,
    },
    "SVM (RBF)": {
        "C": 10.0,
        "gamma": "scale",
        "kernel": "rbf",
        "decision_function_shape": "ovr",
    },
    "KNN": {
        "n_neighbors": 7,
        "weights": "distance",
        "n_jobs": -1,
    },
    "MLP": {
        "hidden_layer_sizes": (64, 32),
        "max_iter": 200,
        "alpha": 0.001,
        "learning_rate": "adaptive",
        "early_stopping": True,
        "random_state": RANDOM_SEED,
    },
}

# ── Dark-theme colour palette (one per genre) ────────────────────────────────
COLOR_PALETTE = [
    "#00ff88", "#ff6b6b", "#4ecdc4", "#ffe66d", "#a855f7",
    "#f97316", "#06b6d4", "#ec4899", "#84cc16", "#f43f5e",
]
GENRE_COLOR_MAP = dict(zip(GENRES, COLOR_PALETTE))

# ── Plot style constants ─────────────────────────────────────────────────────
PLOT_BG = "#1a1a2e"
AXES_BG = "#16213e"
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#2a2a4a"

# ── Feature column groups ────────────────────────────────────────────────────
MFCC_COLS = [f"mfcc_{i}" for i in range(1, 14)]
CHROMA_COLS = [f"chroma_{i}" for i in range(1, 13)]
SPECTRAL_COLS = [
    "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
    "spectral_contrast", "spectral_flatness",
]
RHYTHM_COLS = ["tempo", "zero_crossing_rate", "rms_energy"]
FEATURE_COLS = MFCC_COLS + CHROMA_COLS + SPECTRAL_COLS + RHYTHM_COLS
