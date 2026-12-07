"""Morning report: what finished, what failed, and the headline numbers.

Writes results/<run>/run_summary.md (and prints it). Safe to run at any time,
even on a partial run.

    python -m scripts.summarize_run              # results/final
    RUN=rerun python -m scripts.summarize_run    # a run made with scripts/run_all.sh
"""
import json
from datetime import datetime

import pandas as pd

from src.config import RESULTS_DIR, RUN, SUBJECTS
from src.registry import DEEP_MODELS, FEATURE_MODELS, GATE_NAMES, scope_applies

from scripts.run_stage2 import DEEP_IMPUTES, FEATURE_IMPUTES, LOSSES, SCOPES, SEEDS, SENSORS

OUT = RESULTS_DIR / "run_summary.md"


def md_table(df, floatfmt="{:.3f}"):
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) and pd.notna(v) else ("–" if pd.isna(v) else str(v))
                 for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _read(name):
    f = RESULTS_DIR / name
    return pd.read_csv(f, keep_default_na=False, na_values=[""]) if f.exists() else pd.DataFrame()


def section_status():
    out = ["## Run status", ""]
    log = RESULTS_DIR / "logs" / "run_all.log"
    if not log.exists():
        return out + [f"No run log found (results/{RUN}/logs/run_all.log).", ""]
    lines = log.read_text().splitlines()
    starts = [i for i, l in enumerate(lines) if "RUN STARTED" in l]
    last = lines[starts[-1]:] if starts else lines
    out += [f"Last run (from `results/{RUN}/logs/run_all.log`):", "", "```"] + last + ["```", ""]
    failed = [l for l in last if "FAILED" in l]
    if failed:
        out += [f"**{len(failed)} step(s) failed.** Open the step's log in `results/{RUN}/logs/` and search "
                "for `ERROR` to see the traceback.", ""]
    else:
        out += ["No failed steps in the last run.", ""]
    return out


def section_completeness(s2):
    out = ["## Completeness", ""]
    rows = []
    done = s2.groupby(["model", "sensors"]).size() if len(s2) else pd.Series(dtype=int)
    s1d = _read("stage1_deep.csv")
    for name in FEATURE_MODELS:
        for sensors in SENSORS:
            exp = sum(scope_applies(sensors, sc) for sc in SCOPES) * len(LOSSES) * len(FEATURE_IMPUTES) * len(SEEDS)
            rows.append({"model": name, "sensors": sensors, "stage1": "yes",
                         "stage2 conditions": f"{done.get((name, sensors), 0)}/{exp}"})
    for (m, sensors) in DEEP_MODELS:
        n_ckpt = len(list((RESULTS_DIR / "checkpoints" / f"{m}_{sensors}").glob("S*.pt")))
        s1 = "yes" if len(s1d) and ((s1d["model"] == m) & (s1d["sensors"] == sensors)).any() else "no"
        exp = sum(scope_applies(sensors, sc) for sc in SCOPES) * len(LOSSES) * len(DEEP_IMPUTES) * len(SEEDS)
        rows.append({"model": m, "sensors": sensors, "stage1": f"{s1} ({n_ckpt}/15 folds)",
                     "stage2 conditions": f"{done.get((m, sensors), 0)}/{exp}"})
    df = pd.DataFrame(rows).set_index(["model", "sensors"])
    incomplete = [f"{m}_{s}" for (m, s), r in df.iterrows()
                  if r["stage2 conditions"].split("/")[0] != r["stage2 conditions"].split("/")[1]]
    out += [md_table(df), ""]
    out += [f"**Incomplete:** {', '.join(incomplete)}. Rerun `sh scripts/run_all.sh` to finish them (it resumes).", ""] \
        if incomplete else ["Everything is complete.", ""]
    return out


def section_stage1():
    out = ["## Stage 1: clean data (LOSO, 15 subjects)", ""]
    f1 = _read("stage1_features.csv")
    d1 = _read("stage1_deep.csv")
    main = []
    if len(f1):
        f1["filter"] = f1["filter"].astype(str).str.lower() == "true"
        main.append(f1[(f1["win"] == 60) & f1["filter"] & (f1["norm"] == "all")])
    if len(d1):
        main.append(d1)
    if not main:
        return out + ["No Stage 1 results yet.", ""]
    m = pd.concat(main, ignore_index=True)
    for metric, label in [("macro_f1", "Macro-F1"), ("acc", "Accuracy"), ("fnr", "False negative rate")]:
        out += [f"**{label}** (feature models: 60 s windows, filtered, per-subject z-score)", "",
                md_table(m.pivot_table(index="model", columns="sensors", values=metric)), ""]
    if len(f1):
        out += ["**Pre-processing ablation**: macro-F1 averaged over models and sensor sets", "",
                md_table(f1.pivot_table(index=["win", "filter"], columns="norm", values="macro_f1")), ""]
    return out


def section_stage2(s2):
    out = ["## Stage 2: packet loss (mean ± std over seeds)", ""]
    if not len(s2):
        return out + ["No Stage 2 results yet.", ""]
    s1 = pd.concat([d for d in [_read("stage1_features.csv"), _read("stage1_deep.csv")] if len(d)])
    if "filter" in s1:
        s1 = s1[(s1["win"].isin([30, 60])) & (s1["norm"] == "all") &
                (s1["filter"].astype(str).str.lower() == "true")]
        s1 = s1[~((s1["win"] == 30) & s1["model"].isin(list(FEATURE_MODELS)))]
    clean = s1.set_index(["model", "sensors"])["macro_f1"]
    for scope, title in [("wrist", "Wrist-only loss (Stage 2.1; asymmetric 2.2 for 'both')"),
                         ("all", "Loss on both devices (systemic, Stage 2.2)")]:
        sub = s2[(s2["scope"] == scope) & (s2["impute"] == "spline")]
        if not len(sub):
            continue
        g = sub.groupby(["model", "sensors", "loss"])["macro_f1"]
        tab = (g.mean().map("{:.3f}".format) + " ± " + g.std().fillna(0).map("{:.3f}".format)).unstack("loss")
        tab.columns = [f"{int(c * 100)}%" for c in tab.columns]
        tab.insert(0, "0% (clean)", [f"{clean.get(i, float('nan')):.3f}" for i in tab.index])
        out += [f"**{title}**: macro-F1, spline imputation", "", md_table(tab), ""]

    imp = s2[(s2["scope"] == "wrist") & (s2["loss"] == 0.5)]
    if len(imp):
        out += ["**Imputation at 50% wrist loss**: macro-F1, mean over seeds", "",
                md_table(imp.pivot_table(index=["model", "sensors"], columns="impute", values="macro_f1")), ""]

    se = s2[s2["model"].str.startswith("se_cnn") & (s2["gates"].astype(str).str.startswith("["))]
    if len(se):
        rows = []
        for (model, sensors, scope, loss), g in se.groupby(["model", "sensors", "scope", "loss"]):
            gates = pd.DataFrame([json.loads(x) for x in g["gates"]], columns=GATE_NAMES[sensors]).mean()
            rows.append({"model": model, "sensors": sensors, "scope": scope, "loss": loss,
                         **gates.round(3).to_dict()})
        out += ["**SE-CNN sensor gates** (mean attention weight per sensor; lower = trusted less)", "",
                md_table(pd.DataFrame(rows).set_index(["model", "sensors", "scope", "loss"])), ""]
    return out


def main():
    s2 = _read("stage2.csv")
    r = f"results/{RUN}"
    lines = [f"# Run summary: {RUN} ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"Generated by `scripts/summarize_run.py`. Full results: `{r}/*.csv`; "
             f"per-window predictions: `{r}/predictions/`; logs: `{r}/logs/`. "
             f"What this run contains: `{r}/README.md`.", ""]
    for section in (section_status, lambda: section_completeness(s2), section_stage1, lambda: section_stage2(s2)):
        try:
            lines += section()
        except Exception as e:   # a broken section must not hide the others
            lines += [f"(section failed: {type(e).__name__}: {e})", ""]
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
