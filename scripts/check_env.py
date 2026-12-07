"""Pre-flight check run at the start of run_all.sh.

Logs the code version, software, hardware and what is already finished (so a
resumed run is visible), and stops the run early if something required is
missing.

    python -m scripts.check_env
"""
import platform
import shutil
import subprocess
import sys

import torch

from src.config import CACHE_DIR, RESULTS_DIR, ROOT, RUN, SUBJECTS, WESAD_DIR
from src.log import log
from src.registry import DEEP_MODELS, FEATURE_MODELS

MIN_FREE_GB = 10


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def main():
    problems = []
    log("=== Environment ===")
    log(f"run: {RUN} (outputs in results/{RUN}/)")
    dirty = " (uncommitted changes!)" if _git("status", "--porcelain", "--untracked-files=no") else ""
    log(f"code version: {_git('rev-parse', '--short', 'HEAD')} {_git('log', '-1', '--format=%s')}{dirty}")
    log(f"python {platform.python_version()} | torch {torch.__version__} | "
        f"Apple GPU (MPS) available: {torch.backends.mps.is_available()}")
    log(f"machine: {platform.machine()} macOS {platform.mac_ver()[0]} | CPU cores: {torch.get_num_threads()}")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    log(f"free disk: {free_gb:.0f} GB")
    if free_gb < MIN_FREE_GB:
        problems.append(f"less than {MIN_FREE_GB} GB free disk")
    if any(cfg["device"] == "mps" for cfg in DEEP_MODELS.values()) and not torch.backends.mps.is_available():
        log("WARNING: Apple GPU not available; the transformer will train on the CPU (about 2x slower)")

    log("=== Data ===")
    missing_raw = [s for s in SUBJECTS if not (WESAD_DIR / f"S{s}" / f"S{s}.pkl").exists()]
    missing_cache = [s for s in SUBJECTS if not (CACHE_DIR / f"S{s}.pkl").exists()]
    log(f"WESAD raw files: {len(SUBJECTS) - len(missing_raw)}/15 | cached subjects: "
        f"{len(SUBJECTS) - len(missing_cache)}/15")
    if missing_cache and missing_raw:
        problems.append(f"subjects {missing_raw} have neither raw WESAD data nor a cache")

    log("=== Already finished (a resumed run skips these) ===")
    for path in ["stage1_features.csv", "stage1_deep.csv", "stage2.csv"]:
        f = RESULTS_DIR / path
        n = sum(1 for _ in open(f)) - 1 if f.exists() else 0
        log(f"{path}: {n} result rows")
    for (m, s) in DEEP_MODELS:
        n = len(list((RESULTS_DIR / "checkpoints" / f"{m}_{s}").glob("S*.pt")))
        log(f"checkpoints {m}_{s}: {n}/15 folds trained")
    log(f"feature models: {list(FEATURE_MODELS)}")

    if problems:
        for p in problems:
            log(f"PROBLEM: {p}")
        log("Stopping: fix the problems above and start the run again.")
        sys.exit(1)
    log("Pre-flight check passed.")


if __name__ == "__main__":
    main()
