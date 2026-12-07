"""Stage 1 LOSO training for raw-signal deep models (saves per-fold checkpoints).

    python -m scripts.run_stage1_deep --models dual_cnn_gru se_cnn --sensors chest wrist both
    python -m scripts.run_stage1_deep --models behinaein --sensors chest wrist
    python -m scripts.run_stage1_deep --models dual_cnn_gru_lossaware se_cnn_lossaware

Re-running resumes: folds with an existing checkpoint are not retrained.
"""
import argparse

import pandas as pd

from src.config import RESULTS_DIR
from src.evaluate import summarize
from src.log import Failures, fmt_metrics, log
from src.registry import DEEP_MODELS
from src.train_deep import run_loso


def run(model, sensors, subjects=None):
    cfg = DEEP_MODELS[(model, sensors)]
    name = f"{model}_{sensors}"
    kw = {"subjects": subjects} if subjects else {}
    pred = run_loso(name, cfg["make_model"], cfg["groups"], win_s=cfg["win_s"],
                    train_step_s=cfg["train_step_s"], test_step_s=cfg["test_step_s"],
                    epochs=cfg["epochs"], train_kw=cfg["train_kw"], device=cfg["device"],
                    with_mask=cfg.get("with_mask", False), augment=cfg.get("augment"), **kw)
    res = {"model": model, "win": cfg["win_s"], "filter": True, "norm": "all",
           "sensors": sensors, **summarize(pred)}
    log(f"RESULT {name}: {fmt_metrics(res)}  per-subject macroF1 "
        f"{res['subj_f1_mean']:.3f} ± {res['subj_f1_std']:.3f}")
    if subjects:
        return res
    (RESULTS_DIR / "predictions").mkdir(parents=True, exist_ok=True)
    pred.to_parquet(RESULTS_DIR / "predictions" / f"stage1_{name}.parquet")
    out = RESULTS_DIR / "stage1_deep.csv"
    df = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["model", "sensors"])
    df = df[~((df["model"] == model) & (df["sensors"] == sensors))]
    pd.concat([df, pd.DataFrame([res])], ignore_index=True).to_csv(out, index=False)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["dual_cnn_gru", "se_cnn"])
    p.add_argument("--sensors", nargs="+", default=["chest", "wrist", "both"])
    p.add_argument("--subjects", nargs="+", type=int, default=None)
    a = p.parse_args()
    failures = Failures()
    for m in a.models:
        for s in a.sensors:
            if (m, s) in DEEP_MODELS:
                try:
                    run(m, s, a.subjects)
                except Exception:
                    failures.record(f"{m}_{s}")
    failures.finish()
