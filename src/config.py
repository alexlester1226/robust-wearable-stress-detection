"""Shared paths and constants for the WESAD stress pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WESAD_DIR = ROOT / "WESAD"
CACHE_DIR = ROOT / "data" / "cache"
FEATURE_DIR = ROOT / "data" / "features"
# Each run keeps its outputs in its own folder, results/<run>/. results/final/
# holds the results reported in the paper; a new run (scripts/run_all.sh)
# writes to results/rerun/ unless RUN is set.
CURRENT_RUN = "final"
RUN = os.environ.get("RUN", CURRENT_RUN)
RUNS_DIR = ROOT / "results"
RESULTS_DIR = RUNS_DIR / RUN

SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

# WESAD protocol labels: 1 baseline, 2 stress, 3 amusement.
# Binary task (Schmidt et al. 2018): stress vs. non-stress (baseline + amusement).
CONDITIONS = {1: "baseline", 2: "stress", 3: "amusement"}
STRESS_LABEL = 2

# Signals used per device and their native sampling rates (Hz).
CHEST_FS = 700
SIGNALS = {
    "chest": {"ECG": 700, "EDA": 700, "Resp": 700, "Temp": 700},
    "wrist": {"BVP": 64, "EDA": 4, "TEMP": 4},
}

# Rates signals are brought to after preprocessing (before feature extraction).
TARGET_FS = {
    ("chest", "ECG"): 700,
    ("chest", "EDA"): 4,
    ("chest", "Resp"): 35,
    ("chest", "Temp"): 4,
    ("wrist", "BVP"): 64,
    ("wrist", "EDA"): 4,
    ("wrist", "TEMP"): 4,
}

LOSS_LEVELS = [0.0, 0.05, 0.10, 0.25, 0.50]
