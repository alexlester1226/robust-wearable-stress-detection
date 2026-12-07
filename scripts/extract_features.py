"""Extract window features for every subject under one preprocessing / loss setting.

Examples:
    python -m scripts.extract_features --win 60
    python -m scripts.extract_features --win 60 --no-filter
    python -m scripts.extract_features --win 60 --loss 0.25 --scope wrist --impute spline --seed 1
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.config import FEATURE_DIR, SUBJECTS
from src.features import subject_features
from src.wesad import load_subject


def feature_path(win, filt, loss, scope, impute, seed):
    tag = f"w{win}_{'filt' if filt else 'raw'}_loss{int(loss * 100):02d}_{scope}_{impute}_s{seed}"
    return FEATURE_DIR / f"{tag}.parquet"


def _one(args):
    subject, kw = args
    return subject_features(load_subject(subject), **kw)


def extract(win=60, filt=True, loss=0.0, scope="none", impute="ffill", seed=0,
            workers=6, force=False):
    path = feature_path(win, filt, loss, scope, impute, seed)
    if path.exists() and not force:
        return path
    kw = dict(win_s=win, loss=loss, scope=scope, impute_method=impute,
              use_filter=filt, seed=seed)
    with ProcessPoolExecutor(workers) as ex:
        dfs = list(ex.map(_one, [(s, kw) for s in SUBJECTS]))
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(dfs, ignore_index=True).to_parquet(path)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--win", type=int, default=60)
    p.add_argument("--no-filter", action="store_true")
    p.add_argument("--loss", type=float, default=0.0)
    p.add_argument("--scope", default="none", choices=["none", "wrist", "chest", "all"])
    p.add_argument("--impute", default="ffill", choices=["ffill", "spline", "keepnan"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    print(extract(a.win, not a.no_filter, a.loss, a.scope, a.impute, a.seed, a.workers, a.force))
