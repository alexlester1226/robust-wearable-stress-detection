"""Stage 2: test-time burst packet loss for all methods.

Models are trained on clean data (Stage 1); here only the held-out subject's
data is corrupted. Conditions: scope x loss x imputation x seed.
  scope 'wrist' -> Stage 2.1 for wrist models, Stage 2.2 asymmetric for 'both' models
  scope 'all'   -> Stage 2.2 systemic
  scope 'chest' -> chest-only loss (symmetry check)

    python -m scripts.run_stage2 --part features
    python -m scripts.run_stage2 --part deep

Summary rows are appended to results/<run>/stage2.csv as each condition finishes, and
per-window predictions go to results/<run>/predictions/stage2/<model>_<sensors>/.
Conditions already in stage2.csv are skipped, so a stopped run resumes.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from scripts.extract_features import extract
from src.config import RESULTS_DIR, SUBJECTS
from src.evaluate import loso_features_multi, summarize
from src.log import Failures, Progress, fmt_metrics, fmt_time, log
from src.registry import (DEEP_MODELS, FEATURE_FILTER, FEATURE_MODELS, FEATURE_WIN,
                          GATE_NAMES, scope_applies)
from src.train_deep import CKPT_DIR, load_fold, predict
from src.wesad import load_subject
from src.windows import subject_windows

LOSSES = [0.05, 0.10, 0.25, 0.50]
SCOPES = ["wrist", "all", "chest"]
SEEDS = [0, 1, 2]
FEATURE_IMPUTES = ["ffill", "spline", "keepnan"]
DEEP_IMPUTES = ["ffill", "spline"]   # signal-level 'keepnan' has no meaning for raw-input networks
SENSORS = ["chest", "wrist", "both"]
OUT = RESULTS_DIR / "stage2.csv"
KEY = ["model", "sensors", "scope", "loss", "impute", "seed"]
LOSS_TOLERANCE = 0.03   # warn if the measured missing fraction is further than this from target


def _done():
    if not OUT.exists():
        return set()
    return set(map(tuple, pd.read_csv(OUT, keep_default_na=False)[KEY].astype(str).values))


def _append(rows):
    df = pd.DataFrame(rows)
    if "gates" not in df:
        df["gates"] = ""
    df.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)


def _save_preds(model, sensors, cond, df):
    """One file per condition, so a crash never loses finished conditions."""
    sc, l, imp, sd = cond
    d = RESULTS_DIR / "predictions" / "stage2" / f"{model}_{sensors}"
    d.mkdir(parents=True, exist_ok=True)
    df.assign(scope=sc, loss=l, impute=imp, seed=sd).to_parquet(
        d / f"{sc}_loss{int(l * 100):02d}_{imp}_s{sd}.parquet")


def _key(*vals):
    return tuple(str(v) for v in vals)


def _check_loss(measured, scope, loss, label):
    """Log the actually-missing fraction per device and warn if it is off target."""
    expect = {"chest": loss if scope in ("chest", "all") else 0.0,
              "wrist": loss if scope in ("wrist", "all") else 0.0}
    parts, ok = [], True
    for dev, m in measured.items():
        parts.append(f"{dev}={m:.3f}")
        if abs(m - expect[dev]) > LOSS_TOLERANCE:
            ok = False
    msg = f"    measured missing fraction {' '.join(parts)} (target {loss:.2f} on {scope})"
    log(msg if ok else msg + f"  WARNING: off target for {label}")


def run_features(workers):
    failures = Failures()
    done = _done()
    train_df = pd.read_parquet(extract(win=FEATURE_WIN, filt=FEATURE_FILTER))
    conds = [(sc, l, imp, sd) for sc in SCOPES for l in LOSSES for imp in FEATURE_IMPUTES for sd in SEEDS]
    log(f"Stage 2 features: {len(conds)} corrupted test tables "
        f"({len(SCOPES)} scopes x {len(LOSSES)} losses x {len(FEATURE_IMPUTES)} imputations x "
        f"{len(SEEDS)} seeds), {len(done)} result rows already done")

    tables = {}
    progress = Progress(len(conds))
    for sc, l, imp, sd in conds:
        tag = f"{sc} loss={l:.2f} {imp} seed={sd}"
        try:
            t = time.time()
            df = pd.read_parquet(extract(win=FEATURE_WIN, filt=FEATURE_FILTER, loss=l, scope=sc,
                                         impute=imp, seed=sd, workers=workers))
            tables[(sc, l, imp, sd)] = df
            log(f"features {tag}: {len(df)} windows ({time.time() - t:.0f}s) {progress.step()}")
            measured = {dev: df.filter(like=f"meta_miss_{dev}_").to_numpy().mean()
                        for dev in ("chest", "wrist")}
            _check_loss(measured, sc, l, tag)
        except Exception:
            failures.record(f"feature extraction {tag}")

    for name, (factory, fill) in FEATURE_MODELS.items():
        for sensors in SENSORS:
            todo = {c: df for c, df in tables.items()
                    if scope_applies(sensors, c[0]) and _key(name, sensors, *c) not in done}
            if not todo:
                log(f"{name} {sensors}: all conditions already done")
                continue
            try:
                t = time.time()
                log(f"{name} {sensors}: training 15 LOSO folds once, testing {len(todo)} conditions")
                preds = loso_features_multi(factory, train_df, todo, sensors=sensors, fill_nan=fill)
                rows = []
                for cond, p in sorted(preds.items()):
                    sc, l, imp, sd = cond
                    res = {"model": name, "sensors": sensors, "scope": sc, "loss": l,
                           "impute": imp, "seed": sd, **summarize(p)}
                    rows.append(res)
                    _save_preds(name, sensors, cond, p)
                    log(f"    {name:16s} {sensors:5s} {sc:5s} loss={l:.2f} {imp:7s} s{sd}: {fmt_metrics(res)}")
                _append(rows)
                log(f"{name} {sensors}: done ({fmt_time(time.time() - t)})")
            except Exception:
                failures.record(f"{name} {sensors}")
    failures.finish()


def run_deep(models=None):
    failures = Failures()
    torch.set_num_threads(8)
    done = _done()
    wanted = [k for k in DEEP_MODELS if not models or k[0] in models]
    ready = [k for k in wanted
             if all((CKPT_DIR / f"{k[0]}_{k[1]}" / f"S{s}.pt").exists() for s in SUBJECTS)]
    for k in sorted(set(wanted) - set(ready)):
        n = len(list((CKPT_DIR / f"{k[0]}_{k[1]}").glob("S*.pt")))
        log(f"SKIPPING {k[0]}_{k[1]}: only {n}/15 Stage 1 checkpoints exist (Stage 1 incomplete or failed)")
        failures.items.append(f"{k[0]}_{k[1]} missing checkpoints")
    data = {s: load_subject(s) for s in SUBJECTS}

    # Models that share an input definition share the corrupted windows.
    by_input = {}
    for k in ready:
        cfg = DEEP_MODELS[k]
        by_input.setdefault((id(cfg["groups"]), cfg["win_s"], cfg["test_step_s"],
                             cfg.get("with_mask", False)), []).append(k)

    conds = [(sc, l, imp, sd) for sc in SCOPES for l in LOSSES for imp in DEEP_IMPUTES for sd in SEEDS]
    todo_total = sum(1 for keys in by_input.values() for c in conds
                     if any(scope_applies(k[1], c[0]) and _key(*k, *c) not in done for k in keys))
    log(f"Stage 2 deep: {len(ready)} models ready, {todo_total} condition batches to run")
    progress = Progress(max(todo_total, 1))

    for (_, win_s, step_s, with_mask), keys in by_input.items():
        cfg0 = DEEP_MODELS[keys[0]]
        try:
            folds = {k: {s: load_fold(DEEP_MODELS[k]["make_model"],
                                      CKPT_DIR / f"{k[0]}_{k[1]}" / f"S{s}.pt",
                                      DEEP_MODELS[k]["device"]).eval() for s in SUBJECTS}
                     for k in keys}
        except Exception:
            failures.record(f"loading checkpoints for {keys}")
            continue
        log(f"models {[f'{a}_{b}' for a, b in keys]}: loaded 15 folds each")
        for cond in conds:
            sc, l, imp, sd = cond
            todo = [k for k in keys if scope_applies(k[1], sc) and _key(*k, *cond) not in done]
            if not todo:
                continue
            tag = f"{sc} loss={l:.2f} {imp} seed={sd}"
            try:
                t = time.time()
                wins = {s: subject_windows(data[s], cfg0["groups"], win_s, step_s, loss=l,
                                           scope=sc, impute_method=imp, seed=sd, with_mask=with_mask)
                        for s in SUBJECTS}
                log(f"windows {tag} for {[f'{a}_{b}' for a, b in todo]} ({time.time() - t:.0f}s) "
                    f"{progress.step()}")
                miss = np.concatenate([w["miss"] for w in wins.values()])
                chans = [c[0][0] for g in cfg0["groups"] for c in g]   # device of each channel
                measured = {dev: miss[:, [i for i, d in enumerate(chans) if d == dev]].mean()
                            for dev in ("chest", "wrist") if dev in chans}
                _check_loss(measured, sc, l, tag)
            except Exception:
                failures.record(f"building windows {tag} for {keys}")
                continue
            rows = []
            for k in todo:
                try:
                    parts = []
                    for s in SUBJECTS:
                        prob, gates = predict(folds[k][s], wins[s]["X"])
                        p = pd.DataFrame({"subject": s, "condition": wins[s]["condition"],
                                          "t0": wins[s]["t0"], "label": wins[s]["y"],
                                          "prob": prob, "pred": (prob >= 0.5).astype(int)})
                        if gates is not None:
                            for i in range(gates.shape[1]):
                                p[f"gate_{i}"] = gates[:, i]
                        for i in range(wins[s]["miss"].shape[1]):
                            p[f"miss_{i}"] = wins[s]["miss"][:, i]
                        parts.append(p)
                    p = pd.concat(parts, ignore_index=True)
                    res = {"model": k[0], "sensors": k[1], "scope": sc, "loss": l,
                           "impute": imp, "seed": sd, **summarize(p)}
                    gcols = [c for c in p.columns if c.startswith("gate_")]
                    gate_means = [round(float(p[c].mean()), 4) for c in gcols]
                    res["gates"] = json.dumps(gate_means) if gcols else ""
                    rows.append(res)
                    _save_preds(k[0], k[1], cond, p)
                    msg = f"    {k[0]:13s} {k[1]:5s} {tag}: {fmt_metrics(res)}"
                    if gcols:
                        names = GATE_NAMES[k[1]]
                        msg += "  gates " + " ".join(f"{n}={g:.2f}" for n, g in zip(names, gate_means))
                    log(msg)
                except Exception:
                    failures.record(f"{k[0]}_{k[1]} {tag}")
            if rows:
                _append(rows)
    failures.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["features", "deep"], required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--models", nargs="+", default=None, help="deep part only: limit to these models")
    a = p.parse_args()
    run_features(a.workers) if a.part == "features" else run_deep(a.models)
