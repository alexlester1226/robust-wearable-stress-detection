"""Stage 1 (clean data) LOSO runs for feature-based models.

Sweeps window length x filtering x normalization x sensor set and writes one
summary row per run to results/<run>/stage1_features.csv (per-window predictions go
to results/<run>/predictions/).
"""
import argparse
import time

import pandas as pd

from scripts.extract_features import extract
from src.config import RESULTS_DIR
from src.evaluate import loso_features, summarize
from src.log import Failures, Progress, fmt_metrics, log
from src.registry import FEATURE_MODELS as MODELS

KEY = ["model", "win", "filter", "norm", "sensors"]


def _save_row(out_csv, res):
    """Write each result as soon as it exists, replacing any older row with the same key."""
    new = pd.DataFrame([res])
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        old = old.merge(new[KEY], on=KEY, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out_csv, index=False)


def main(models, wins, filters, norms, sensors_list):
    pred_dir = RESULTS_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "stage1_features.csv"
    failures = Failures()
    progress = Progress(len(wins) * len(filters) * len(norms) * len(sensors_list) * len(models))
    log(f"Stage 1 feature models: {models} | windows {wins} | filter {filters} | "
        f"norms {norms} | sensors {sensors_list}")
    for win in wins:
        for filt in filters:
            df = pd.read_parquet(extract(win=win, filt=filt))
            log(f"feature table w{win} {'filtered' if filt else 'raw'}: {len(df)} windows, "
                f"{df['subject'].nunique()} subjects, {df['label'].mean():.0%} stress")
            for norm in norms:
                for sensors in sensors_list:
                    for name in models:
                        tag = f"{name}_w{win}_{'filt' if filt else 'raw'}_{norm}_{sensors}"
                        try:
                            factory, fill = MODELS[name]
                            t = time.time()
                            pred = loso_features(factory, df, sensors=sensors, norm=norm, fill_nan=fill)
                            pred.to_parquet(pred_dir / f"stage1_{tag}.parquet")
                            res = {"model": name, "win": win, "filter": filt, "norm": norm,
                                   "sensors": sensors, **summarize(pred)}
                            _save_row(out_csv, res)
                            per = pred.groupby("subject").apply(
                                lambda g: (g["label"] == g["pred"]).mean(), include_groups=False)
                            log(f"{tag:48s} {fmt_metrics(res)} | worst subject S{per.idxmin()} "
                                f"acc={per.min():.2f} ({time.time() - t:.0f}s) {progress.step()}")
                        except Exception:
                            failures.record(tag)
    failures.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--wins", nargs="+", type=int, default=[30, 60])
    p.add_argument("--filters", nargs="+", default=["filt", "raw"])
    p.add_argument("--norms", nargs="+", default=["none", "all", "baseline"])
    p.add_argument("--sensors", nargs="+", default=["chest", "wrist", "both"])
    a = p.parse_args()
    main(a.models, a.wins, [f == "filt" for f in a.filters], a.norms, a.sensors)
