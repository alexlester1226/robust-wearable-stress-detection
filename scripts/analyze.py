"""Report tables and figures from one run's results.

Reads results/<run>/ (CSVs + per-window predictions) and writes:
  results/<run>/analysis/tables/   T*.md (readable), T*.csv (raw), T*.tex (LaTeX for the report)
  results/<run>/analysis/figures/  F*.png (300 dpi) and F*.pdf (vector, for LaTeX)
  results/<run>/analysis/index.html  gallery of every table and figure with a caption

    python -m scripts.analyze             # results/final (the paper's results)
    RUN=rerun python -m scripts.analyze   # a run you made with scripts/run_all.sh

Conventions (fixed for every figure):
  - colour = method family, the same in every figure; marker shape also identifies it
  - solid line / filled marker = A variant or literature model; dashed / hollow = B variant
  - Stage 2 headline imputation: ffill (PCHIP spline is within 0.012 of it, see T5)
  - error bars: std over the 3 packet-loss seeds
  - significance: two-sided Wilcoxon signed-rank on per-subject macro-F1 (15 subjects),
    Holm-corrected across all tests in T7
"""
import json
import warnings

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from src.config import RESULTS_DIR, RUN, SIGNALS, WESAD_DIR
from src.log import log
from src.registry import GATE_NAMES
from src.signal_proc import apply_mask, draw_packet_masks, impute
from src.wesad import load_subject

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = RESULTS_DIR / "analysis"
TAB, FIG = OUT / "tables", OUT / "figures"
P = RESULTS_DIR / "predictions"
IMP = "ffill"
LOSSES = [0.0, 0.05, 0.10, 0.25, 0.50]

# ---------------------------------------------------------------- styling
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Categorical slots validated (light, adjacent pairs) with the dataviz palette validator.
FAMILY = {
    "catboost": ("CatBoost", "#2a78d6", "o"),
    "dual_cnn_gru": ("Dual CNN-GRU", "#eb6834", "s"),
    "se_cnn": ("SE-CNN", "#1baf7a", "^"),
    "schmidt_rf": ("Schmidt RF", "#eda100", "D"),
    "bobade_ann": ("Bobade ANN", "#e87ba4", "v"),
    "behinaein": ("Behinaein", "#6250d6", "P"),
}
MODELS = {  # model -> (family, variant)
    "schmidt_rf": ("schmidt_rf", "lit"), "bobade_ann": ("bobade_ann", "lit"),
    "behinaein": ("behinaein", "lit"),
    "catboost": ("catboost", "A"), "catboost_masked": ("catboost", "B"),
    "dual_cnn_gru": ("dual_cnn_gru", "A"), "dual_cnn_gru_lossaware": ("dual_cnn_gru", "B"),
    "se_cnn": ("se_cnn", "A"), "se_cnn_lossaware": ("se_cnn", "B"),
}
ORDER = list(MODELS)
SENSOR_STYLE = {"chest": ("Chest", "#52514e", "o"), "wrist": ("Wrist", "#e34948", "s"),
                "both": ("Both", "#2a78d6", "D")}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "pdf.fonttype": 42,
})


def label(m):
    fam, var = MODELS[m]
    return FAMILY[fam][0] + ("" if var == "lit" else f" {var}")


def style(m):
    fam, var = MODELS[m]
    _, c, mk = FAMILY[fam]
    b = var == "B"
    return dict(color=c, marker=mk, linestyle="--" if b else "-",
                markerfacecolor=SURFACE if b else c, markeredgecolor=c, markeredgewidth=1.1)


GALLERY = []   # (kind, id, title, caption, path or html)


def save_fig(fig, fid, title, caption):
    fig.savefig(FIG / f"{fid}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{fid}.pdf", bbox_inches="tight")
    plt.close(fig)
    GALLERY.append(("fig", fid, title, caption, f"figures/{fid}.png"))
    log(f"figure {fid}: {title}")


def save_table(df, tid, title, caption, floatfmt="{:.3f}"):
    df.to_csv(TAB / f"{tid}.csv")
    shown = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df.copy()
    for c in shown.columns:
        if pd.api.types.is_float_dtype(shown[c]):
            shown[c] = shown[c].map(lambda v: "–" if pd.isna(v) else floatfmt.format(v))
    shown = shown.fillna("–").astype(str)
    multi = isinstance(df.index, pd.MultiIndex)
    md = shown.to_markdown(index=not multi)
    (TAB / f"{tid}.md").write_text(f"# {tid}: {title}\n\n{caption}\n\n{md}\n")
    (TAB / f"{tid}.tex").write_text(shown.to_latex(escape=True, index=not multi))
    GALLERY.append(("tab", tid, title, caption, shown.to_html(classes="t", border=0, index=not multi)))
    log(f"table {tid}: {title}")


# ---------------------------------------------------------------- data
def read(name):
    return pd.read_csv(RESULTS_DIR / name, keep_default_na=False, na_values=[""])


def stage1():
    f = read("stage1_features.csv")
    f["filter"] = f["filter"].astype(str).str.lower() == "true"
    main = f[(f["win"] == 60) & f["filter"] & (f["norm"] == "all")]
    return pd.concat([main, read("stage1_deep.csv")], ignore_index=True), f


def subj_f1(df):
    return df.groupby("subject").apply(
        lambda g: f1_score(g["label"], g["pred"], average="macro", zero_division=0),
        include_groups=False)


def s1_subjects(m, s):
    name = f"stage1_{m}_{s}.parquet" if m in ("behinaein",) or "cnn" in m \
        else f"stage1_{m}_w60_filt_all_{s}.parquet"
    return subj_f1(pd.read_parquet(P / name))


def s2_subjects(m, s, scope, loss, imp=IMP):
    if loss == 0:
        return s1_subjects(m, s)
    parts = [subj_f1(pd.read_parquet(P / "stage2" / f"{m}_{s}" /
                                     f"{scope}_loss{int(round(loss * 100)):02d}_{imp}_s{sd}.parquet"))
             for sd in range(3)]
    return pd.concat(parts, axis=1).mean(axis=1)


def curve(s2, clean, m, s, scope, metric="macro_f1", imp=IMP):
    sub = s2[(s2.model == m) & (s2.sensors == s) & (s2.scope == scope) & (s2.impute == imp)]
    g = sub.groupby("loss")[metric]
    mean, std = g.mean(), g.std()
    c0 = clean.set_index(["model", "sensors"])[metric].get((m, s), np.nan)
    return (np.array([c0] + [mean.get(l, np.nan) for l in LOSSES[1:]]),
            np.array([0.0] + [std.get(l, np.nan) for l in LOSSES[1:]]))


# ---------------------------------------------------------------- tables
PUBLISHED = [  # (model, sensors, published macro-F1, published accuracy, note)
    ("schmidt_rf", "chest", 0.9044, 0.9201, "Schmidt et al. 2018, RF, chest physiological"),
    ("schmidt_rf", "wrist", 0.8610, 0.8833, "Schmidt et al. 2018, RF, wrist physiological"),
    ("schmidt_rf", "both", 0.8602, 0.8791, "Schmidt et al. 2018, RF, all physiological"),
    ("bobade_ann", "both", 0.9424, 0.9521, "Bobade & Vani 2020, ANN, chest + wrist (incl. ACC, EMG)"),
    ("behinaein", "chest", 0.697, 0.804, "Behinaein et al. 2021, chest ECG, no calibration"),
]


def tables(s1, f1all, s2):
    idx = [m for m in ORDER if m in set(s1.model)]
    rows = {}
    for metric, name in [("macro_f1", "Macro-F1"), ("acc", "Accuracy"), ("fnr", "FNR")]:
        t = s1.pivot_table(index="model", columns="sensors", values=metric).reindex(idx)
        for s in ["chest", "wrist", "both"]:
            rows[(name, s.capitalize())] = t.get(s)
    t1 = pd.DataFrame(rows)
    t1.index = [label(m) for m in idx]
    save_table(t1, "T1", "Stage 1: all models on clean data",
               "LOSO over 15 subjects. Feature models: 60 s windows, filtered, per-subject z-score. "
               "FNR = share of stress windows missed. Behinaein is ECG (chest) / BVP (wrist) only.")

    c = s1.set_index(["model", "sensors"])
    t2 = pd.DataFrame([{"Method": label(m), "Sensors": s.capitalize(), "Published macro-F1": f,
                        "Published acc.": a, "Our macro-F1": c.loc[(m, s), "macro_f1"],
                        "Our acc.": c.loc[(m, s), "acc"], "Source": note}
                       for m, s, f, a, note in PUBLISHED]).set_index("Method")
    save_table(t2, "T2", "Literature re-implementations vs their published numbers",
               "Published numbers are LOSO, binary stress vs non-stress. Our re-implementations use our "
               "shared features/pre-processing (no ACC/EMG), which explains part of the difference.")

    t3 = f1all.pivot_table(index=["win", "filter"], columns="norm", values="macro_f1")
    t3 = t3[["none", "baseline", "all"]]
    t3.index = [f"{w} s, {'filtered' if fl else 'raw'}" for w, fl in t3.index]
    t3.columns = ["No normalization", "Baseline-period z-score", "Whole-recording z-score"]
    save_table(t3, "T3", "Pre-processing ablation (feature models)",
               "Macro-F1 averaged over the 4 feature models and 3 sensor sets.")

    settings = [("wrist", "wrist", "Wrist-only models, wrist loss (Stage 2.1)"),
                ("chest", "chest", "Chest-only models, chest loss"),
                ("both", "wrist", "Chest+wrist models, wrist loss only (Stage 2.2 asymmetric)"),
                ("both", "all", "Chest+wrist models, loss on both devices (Stage 2.2 systemic)")]
    for k, (sens, scope, title) in enumerate(settings):
        rows = []
        for m in ORDER:
            mean, std = curve(s2, s1, m, sens, scope)
            if np.isnan(mean).all():
                continue
            r = {"Model": label(m)}
            for l, mu, sd in zip(LOSSES, mean, std):
                r[f"{int(l * 100)}%"] = f"{mu:.3f}" if l == 0 else f"{mu:.3f} ± {sd:.3f}"
            r["Drop 0→50%"] = f"{mean[-1] - mean[0]:+.3f}"
            rows.append(r)
        save_table(pd.DataFrame(rows).set_index("Model"), f"T4{'abcd'[k]}", f"Stage 2: {title}",
                   "Macro-F1, ffill imputation, mean ± std over 3 seeds. 0% = Stage 1 clean result.")

    imp = s2[(s2.loss == 0.5) & (((s2.sensors == "wrist") & (s2.scope == "wrist")) |
                                 ((s2.sensors == "both") & (s2.scope == "wrist")) |
                                 ((s2.sensors == "chest") & (s2.scope == "chest")))]
    t5 = imp.pivot_table(index=["sensors", "model"], columns="impute", values="macro_f1")
    t5 = t5.reindex([(s, m) for s in ["wrist", "chest", "both"] for m in ORDER if (s, m) in t5.index])
    t5.index = [f"{label(m)} ({s}, {'chest' if s == 'chest' else 'wrist'} loss)" for s, m in t5.index]
    t5 = t5[["ffill", "spline", "keepnan"]]
    t5.columns = ["ffill", "PCHIP spline", "keepnan (blank features)"]
    save_table(t5, "T5", "Imputation comparison at 50% loss",
               "Macro-F1, mean over 3 seeds. keepnan applies to feature models only.")

    rows = []
    for fam, (sens, scope, imp_) in {"catboost": ("both", "wrist", "keepnan"),
                                     "dual_cnn_gru": ("wrist", "wrist", "ffill"),
                                     "se_cnn": ("wrist", "wrist", "ffill")}.items():
        a, b = [m for m in ORDER if MODELS[m] == (fam, "A")][0], [m for m in ORDER if MODELS[m] == (fam, "B")][0]
        for s in ["chest", "wrist", "both"]:
            ca, cb = c.loc[(a, s), "macro_f1"], c.loc[(b, s), "macro_f1"]
            sc = {"chest": "chest", "wrist": "wrist", "both": scope}[s]
            ia = "keepnan" if fam == "catboost" else "ffill"
            la = s2[(s2.model == a) & (s2.sensors == s) & (s2.scope == sc) & (s2.impute == ia) & (s2.loss == 0.5)].macro_f1.mean()
            lb = s2[(s2.model == b) & (s2.sensors == s) & (s2.scope == sc) & (s2.impute == ia) & (s2.loss == 0.5)].macro_f1.mean()
            rows.append({"Model": FAMILY[fam][0], "Sensors": s.capitalize(),
                         "Loss setting": f"50% {sc} loss, {ia}", "A clean": ca, "B clean": cb,
                         "B−A clean": cb - ca, "A at 50%": la, "B at 50%": lb, "B−A at 50%": lb - la})
    save_table(pd.DataFrame(rows).set_index("Model"), "T6", "A vs B: clean accuracy vs robustness",
               "A = trained on clean data, B = trained to expect missing data. CatBoost is shown with "
               "keepnan (blank features), where its B variant was designed to help; the CNNs with ffill.")
    return c


def wilcoxon_table(s2):
    tests = []

    def add(group, desc, a, b):
        a, b = a.align(b, join="inner")
        p = wilcoxon(a, b).pvalue if (a != b).any() else 1.0
        tests.append({"Group": group, "Comparison": desc, "Mean diff": float(np.mean(a - b)),
                      "Better": int((a > b).sum()), "Worse": int((a < b).sum()), "p": p})

    for s in ["chest", "wrist", "both"]:
        for mine, lit in [("catboost_masked", "bobade_ann"), ("catboost_masked", "schmidt_rf")]:
            add("Clean: ours vs literature", f"{label(mine)} vs {label(lit)}, {s}",
                s1_subjects(mine, s), s1_subjects(lit, s))
    for s in ["chest", "wrist", "both"]:
        add("Clean: ours vs literature", f"Dual CNN-GRU A vs Bobade ANN, {s}",
            s1_subjects("dual_cnn_gru", s), s1_subjects("bobade_ann", s))
    for m in ["schmidt_rf", "bobade_ann", "catboost_masked", "dual_cnn_gru"]:
        for hi, lo in [("chest", "wrist"), ("both", "chest")]:
            add("Clean: sensor sets", f"{label(m)}, {hi} vs {lo}", s1_subjects(m, hi), s1_subjects(m, lo))
    for fam, a, b in [("catboost", "catboost", "catboost_masked"), ("dual_cnn_gru", "dual_cnn_gru", "dual_cnn_gru_lossaware"),
                      ("se_cnn", "se_cnn", "se_cnn_lossaware")]:
        for s in ["chest", "wrist", "both"]:
            add("Clean: B vs A", f"{FAMILY[fam][0]} B vs A, {s}", s1_subjects(b, s), s1_subjects(a, s))
    for fam, a, b in [("dual_cnn_gru", "dual_cnn_gru", "dual_cnn_gru_lossaware"), ("se_cnn", "se_cnn", "se_cnn_lossaware")]:
        for s, sc in [("wrist", "wrist"), ("chest", "chest"), ("both", "wrist"), ("both", "all")]:
            add("50% loss: B vs A", f"{FAMILY[fam][0]} B vs A, {s} models, {sc} loss, ffill",
                s2_subjects(b, s, sc, 0.5), s2_subjects(a, s, sc, 0.5))
    for s, sc in [("wrist", "wrist"), ("both", "wrist"), ("both", "all")]:
        add("50% loss: B vs A", f"CatBoost B vs A, {s} models, {sc} loss, keepnan",
            s2_subjects("catboost_masked", s, sc, 0.5, "keepnan"), s2_subjects("catboost", s, sc, 0.5, "keepnan"))
    for m in ["dual_cnn_gru_lossaware", "se_cnn_lossaware"]:
        for lit in ["bobade_ann", "schmidt_rf"]:
            add("50% loss: ours vs literature", f"{label(m)} vs {label(lit)}, wrist models, wrist loss",
                s2_subjects(m, "wrist", "wrist", 0.5), s2_subjects(lit, "wrist", "wrist", 0.5))
    # Our best model in each loss setting vs each literature method that covers it.
    for m, s, sc, where in [("catboost_masked", "chest", "chest", "chest models, chest loss"),
                            ("catboost_masked", "both", "wrist", "both models, wrist loss"),
                            ("catboost_masked", "both", "all", "both models, all loss")]:
        for lit in ["bobade_ann", "schmidt_rf"]:
            add("50% loss: ours vs literature", f"{label(m)} vs {label(lit)}, {where}",
                s2_subjects(m, s, sc, 0.5), s2_subjects(lit, s, sc, 0.5))
    # B networks were trained on simulated loss and the transformer was not, so the
    # clean-trained A networks are also compared with it (same training conditions).
    for m, s in [("dual_cnn_gru_lossaware", "wrist"), ("se_cnn_lossaware", "wrist"),
                 ("dual_cnn_gru_lossaware", "chest"), ("se_cnn_lossaware", "chest"),
                 ("dual_cnn_gru", "wrist"), ("se_cnn", "wrist"),
                 ("dual_cnn_gru", "chest"), ("se_cnn", "chest")]:
        add("50% loss: ours vs literature", f"{label(m)} vs Behinaein, {s} models, {s} loss",
            s2_subjects(m, s, s, 0.5), s2_subjects("behinaein", s, s, 0.5))
    for m, s, sc in [("dual_cnn_gru", "chest", "chest"), ("se_cnn", "chest", "chest"), ("behinaein", "chest", "chest"),
                     ("schmidt_rf", "chest", "chest"), ("dual_cnn_gru", "wrist", "wrist")]:
        add("Imputation", f"{label(m)} {s}: PCHIP spline vs ffill, 50% {sc} loss",
            s2_subjects(m, s, sc, 0.5, "spline"), s2_subjects(m, s, sc, 0.5, "ffill"))

    t = pd.DataFrame(tests)
    # Holm correction across every test in the table.
    order = np.argsort(t["p"].values)
    n = len(t)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n - rank) * t["p"].values[i]))
        adj[i] = running
    t["p (Holm)"] = adj
    t["Significant"] = np.where(t["p (Holm)"] < 0.05, "yes", "no")
    t = t.set_index(["Group", "Comparison"])
    save_table(t, "T7", "Significance tests (Wilcoxon signed-rank, per-subject macro-F1)",
               f"{n} paired tests over 15 subjects. Mean diff = first minus second. Better/Worse = subjects "
               "where the first model scored higher/lower. Stage 2 per-subject F1 is averaged over 3 seeds. "
               "p (Holm) corrects for running all tests together.", floatfmt="{:.4f}")
    return t


def gate_table(s2):
    rows = []
    se = s2[s2.model.str.startswith("se_cnn") & (s2.impute == IMP) & (s2.loss == 0.5)]
    for (m, s, sc), g in se.groupby(["model", "sensors", "scope"]):
        gates = pd.DataFrame([json.loads(x) for x in g.gates], columns=GATE_NAMES[s]).mean()
        rows.append({"Model": label(m), "Sensors": s, "Loss on": sc, **gates.round(3).to_dict()})
    t = pd.DataFrame(rows).set_index(["Model", "Sensors", "Loss on"])
    save_table(t, "T8", "SE-CNN sensor gates at 50% loss",
               "Mean gate weight per sensor (higher = trusted more). A failing-sensor detector would show "
               "lower gates for the device losing packets.")


# ---------------------------------------------------------------- figures
def fig_stage1(s1):
    idx = [m for m in ORDER if m in set(s1.model)][::-1]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    t = s1.set_index(["model", "sensors"])
    for k, (s, (name, col, mk)) in enumerate(SENSOR_STYLE.items()):
        ys = [i + (k - 1) * 0.22 for i in range(len(idx))]
        xs = [t["macro_f1"].get((m, s), np.nan) for m in idx]
        ax.scatter(xs, ys, color=col, marker=mk, s=22, label=name, zorder=3,
                   edgecolor=SURFACE, linewidth=0.6)
    ax.set_yticks(range(len(idx)), [label(m) for m in idx])
    for i in range(len(idx)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f1f0ed", zorder=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro-F1 (clean data, LOSO)")
    ax.set_xlim(0.7, 1.0)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), handletextpad=0.2)
    save_fig(fig, "F1", "Stage 1: clean macro-F1 per model and sensor set",
             "Every model on clean data. Feature models score highest with both devices; the CNNs do best "
             "on the wrist; Behinaein is lowest. All of our models are within noise of the best literature "
             "model (see T7).")


def fig_subjects(s1):
    sets = [("wrist", ["schmidt_rf", "bobade_ann", "behinaein", "catboost", "catboost_masked",
                       "dual_cnn_gru", "dual_cnn_gru_lossaware", "se_cnn", "se_cnn_lossaware"]),
            ("both", ["schmidt_rf", "bobade_ann", "catboost", "catboost_masked",
                      "dual_cnn_gru", "dual_cnn_gru_lossaware", "se_cnn", "se_cnn_lossaware"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (s, ms) in zip(axes, sets):
        for i, m in enumerate(ms):
            v = s1_subjects(m, s).values
            st = style(m)
            ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="none", edgecolor=INK2, linewidth=0.8),
                       medianprops=dict(color=INK, linewidth=1.2),
                       whiskerprops=dict(color=INK2, linewidth=0.8), capprops=dict(color=INK2, linewidth=0.8))
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=st["color"], marker=st["marker"],
                       facecolor=st["markerfacecolor"], linewidth=0.8, zorder=3)
        ax.set_xticks(range(len(ms)), [label(m) for m in ms], rotation=45, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{s.capitalize()} sensors")
    axes[0].set_ylabel("Per-subject macro-F1")
    axes[0].set_ylim(0.3, 1.02)
    save_fig(fig, "F2", "Stage 1: per-subject spread",
             "Each dot is one held-out subject. Spread between subjects (often 0.1–0.2) is much larger "
             "than the gaps between models, which is why most clean-data differences are not significant.")


def _curves(ax, s2, s1, sens, scope, models, metric="macro_f1", imp=IMP):
    for m in models:
        mean, std = curve(s2, s1, m, sens, scope, metric, imp)
        if np.isnan(mean).all():
            continue
        x = np.array(LOSSES) * 100
        ax.errorbar(x, mean, yerr=std, label=label(m), capsize=1.5, elinewidth=0.8, **style(m))
    ax.set_xticks([0, 5, 10, 25, 50])
    ax.set_xlabel("Packet loss (%)")


def fig_degradation(s2, s1):
    panels = [("wrist", "wrist", "Wrist-only models, wrist loss"),
              ("chest", "chest", "Chest-only models, chest loss"),
              ("both", "wrist", "Chest+wrist models, wrist loss (asymmetric)"),
              ("both", "all", "Chest+wrist models, both devices lose (systemic)")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharey=True)
    for ax, (sens, scope, title) in zip(axes.flat, panels):
        _curves(ax, s2, s1, sens, scope, ORDER)
        ax.set_title(title)
        ax.set_ylim(0.55, 1.0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_fig(fig, "F3", "Stage 2: macro-F1 vs packet loss, all models",
             "ffill imputation, error bars = std over 3 seeds. With one device, the A-variant CNNs and "
             "Behinaein fall fastest; B variants stay flat. With both devices, every model is nearly flat "
             "under wrist loss — the second sensor covers for the failing one.")


def fig_fnr(s2, s1):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, (sens, scope, title) in zip(axes, [("wrist", "wrist", "Wrist-only models, wrist loss"),
                                               ("chest", "chest", "Chest-only models, chest loss")]):
        _curves(ax, s2, s1, sens, scope, ORDER, metric="fnr")
        ax.set_title(title)
    axes[0].set_ylabel("False negative rate (stress missed)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_fig(fig, "F4", "Stage 2: missed stress (FNR) vs packet loss",
             "Share of stress windows classified as non-stress. Lower is better. Shows how packet loss "
             "makes models miss stress, the costly error for a stress monitor.")


def fig_ab(s2, s1):
    panels = [("catboost", "both", "wrist", "keepnan", "CatBoost, chest+wrist, wrist loss\n(blank features)"),
              ("dual_cnn_gru", "wrist", "wrist", "ffill", "Dual CNN-GRU, wrist-only, wrist loss"),
              ("se_cnn", "wrist", "wrist", "ffill", "SE-CNN, wrist-only, wrist loss")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, (fam, sens, scope, imp, title) in zip(axes, panels):
        ms = [m for m in ORDER if MODELS[m][0] == fam]
        _curves(ax, s2, s1, sens, scope, ms, imp=imp)
        ax.set_title(title)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0.55, 1.0)
    fig.tight_layout()
    save_fig(fig, "F5", "Training with missing data: A vs B in all three of our model families",
             "A = clean training (solid), B = trained to expect missing data (dashed, hollow). In each family "
             "B holds up under heavy single-device loss (all significant, T7), at a small clean-data cost "
             "for the CNNs.")


def fig_tradeoff(s2, s1):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    for ax, (sens, scope, title) in zip(axes, [("wrist", "wrist", "Wrist-only models, 50% wrist loss"),
                                               ("chest", "chest", "Chest-only models, 50% chest loss")]):
        lo, hi = 1, 0
        for m in ORDER:
            mean, _ = curve(s2, s1, m, sens, scope)
            if np.isnan(mean).all():
                continue
            st = style(m)
            ax.scatter(mean[0], mean[-1], s=34, color=st["color"], marker=st["marker"],
                       facecolor=st["markerfacecolor"], linewidth=1.1, zorder=3, label=label(m))
            lo, hi = min(lo, mean[0], mean[-1]), max(hi, mean[0], mean[-1])
        ax.plot([lo - 0.02, hi + 0.02], [lo - 0.02, hi + 0.02], color=INK2, linewidth=0.8, linestyle=":")
        ax.text(hi + 0.015, hi + 0.015, "no drop", fontsize=6, color=INK2, ha="right", va="bottom")
        ax.set_xlabel("Clean macro-F1")
        ax.set_title(title)
    axes[0].set_ylabel("Macro-F1 at 50% loss")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_fig(fig, "F6", "Clean accuracy vs robustness",
             "Points on the dotted line lose nothing under loss. B variants sit on the line but further "
             "left (lower clean score); A-variant CNNs and Behinaein sit far below it.")


def fig_imputation(s2):
    sel = [("wrist", "wrist"), ("chest", "chest")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    imps = [("ffill", "ffill", "#52514e"), ("spline", "PCHIP spline", "#2a78d6"), ("keepnan", "keepnan", "#eb6834")]
    for ax, (sens, scope) in zip(axes, sel):
        ms = [m for m in ORDER if len(s2[(s2.model == m) & (s2.sensors == sens)])]
        x = np.arange(len(ms))
        for k, (imp, name, col) in enumerate(imps):
            v = [s2[(s2.model == m) & (s2.sensors == sens) & (s2.scope == scope) & (s2.impute == imp) &
                    (s2.loss == 0.5)].macro_f1.mean() for m in ms]
            ax.bar(x + (k - 1) * 0.27, v, width=0.25, color=col, label=name, edgecolor=SURFACE, linewidth=0.6)
        ax.set_xticks(x, [label(m) for m in ms], rotation=45, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{sens.capitalize()}-only models, 50% {scope} loss")
        ax.set_ylim(0.5, 1.0)
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(ncol=3, loc="upper left")
    save_fig(fig, "F7", "Imputation comparison at 50% loss",
             "ffill and PCHIP spline are nearly identical. Blanking features (keepnan, feature models only) "
             "hurts every model, CatBoost B the least when a second device exists (see T5).")


def fig_redundancy(s2, s1):
    ms = [m for m in ORDER if len(s2[(s2.model == m) & (s2.sensors == "both")])]
    rows = []
    for m in ms:
        clean = s1.set_index(["model", "sensors"]).macro_f1[(m, "both")]
        w = s2[(s2.model == m) & (s2.sensors == "both") & (s2.scope == "wrist") & (s2.impute == IMP) & (s2.loss == 0.5)].macro_f1.mean()
        a = s2[(s2.model == m) & (s2.sensors == "both") & (s2.scope == "all") & (s2.impute == IMP) & (s2.loss == 0.5)].macro_f1.mean()
        ww = curve(s2, s1, m, "wrist", "wrist")[0]
        rows.append((m, w - clean, a - clean, ww[-1] - ww[0]))
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    y = np.arange(len(rows))[::-1]
    for (m, dw, da, dwo), yi in zip(rows, y):
        st = style(m)
        ax.plot([dwo, dw], [yi, yi], color=GRID, linewidth=2, zorder=1, solid_capstyle="round")
        ax.scatter(dwo, yi, marker="o", s=22, color="#e34948", zorder=3, label="Wrist-only model, wrist loss" if yi == y[0] else None)
        ax.scatter(dw, yi, marker="s", s=22, color="#2a78d6", zorder=3, label="Chest+wrist model, wrist loss" if yi == y[0] else None)
        ax.scatter(da, yi, marker="D", s=18, facecolor=SURFACE, edgecolor="#52514e", linewidth=1, zorder=3,
                   label="Chest+wrist model, both lose" if yi == y[0] else None)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.set_yticks(y, [label(m) for m, *_ in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in macro-F1, clean → 50% loss")
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=1)
    save_fig(fig, "F8", "Sensor redundancy: the same 50% wrist loss with and without the chest",
             "Red: the model only has the wrist. Blue: the model also has the chest, which covers for the "
             "failing wrist, so the drop nearly vanishes. Grey: both devices lose 50%.")


def fig_redundancy_curves(s2, s1):
    """Report figure: the same wrist loss, without (left) and with (right) the chest."""
    panels = [("wrist", "wrist", "Wrist only"), ("both", "wrist", "Chest + wrist")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.15), sharey=True)
    for ax, (sens, scope, title) in zip(axes, panels):
        _curves(ax, s2, s1, sens, scope, ORDER)
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0.58, 1.0)
        ax.set_xticks([0, 10, 25, 50])
        ax.set_xlabel("Wrist packet loss (%)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        for ln in ax.get_lines():
            ln.set_markersize(3.5)
            ln.set_linewidth(1.1)
    axes[0].set_ylabel("Macro-F1", fontsize=7)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=6,
               handlelength=2.2, columnspacing=0.8, frameon=False)
    fig.tight_layout(w_pad=0.6)
    save_fig(fig, "F13", "Sensor redundancy as degradation curves",
             "The same wrist packet loss for wrist-only models (left) and chest+wrist models (right), ffill, "
             "std over 3 seeds. The clean-trained CNNs and the transformer fall with the wrist alone; with "
             "the chest available every model stays flat. Behinaein has no chest+wrist version.")


def fig_gates(s2):
    names = GATE_NAMES["both"]
    pretty = [n.replace("_", " ") for n in names]
    # colour = device (chest blue, wrist orange), marker = signal
    sig_marker = {"ECG": "o", "BVP": "o", "EDA": "s", "Temp": "^", "TEMP": "^", "Resp": "D"}
    cols = ["#2a78d6" if n.startswith("chest") else "#eb6834" for n in names]
    mks = [sig_marker[n.split("_")[1]] for n in names]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey=True, sharex=True)
    for r, m in enumerate(["se_cnn", "se_cnn_lossaware"]):
        for cidx, scope in enumerate(["chest", "wrist"]):
            ax = axes[r, cidx]
            g = s2[(s2.model == m) & (s2.sensors == "both") & (s2.scope == scope) & (s2.impute == IMP)]
            by = {l: pd.DataFrame([json.loads(x) for x in gg.gates], columns=names).mean()
                  for l, gg in g.groupby("loss")}
            df = pd.DataFrame(by).T.sort_index()
            for k, n in enumerate(names):
                lossy = n.startswith(scope)
                ax.plot(df.index * 100, df[n], color=cols[k], marker=mks[k], label=pretty[k],
                        linestyle="-" if lossy else ":", markerfacecolor=cols[k] if lossy else SURFACE)
            ax.set_title(f"{label(m)}: {scope} loses packets")
            ax.set_xticks([5, 10, 25, 50])
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean gate weight")
    for ax in axes[1]:
        ax.set_xlabel("Packet loss (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.02, "Blue = chest sensors, orange = wrist sensors. Solid, filled = the device losing packets; "
             "dotted, hollow = the device still working.", ha="center", fontsize=7, color=INK2)
    fig.tight_layout()
    save_fig(fig, "F9", "SE-CNN sensor gates vs packet loss (chest+wrist models)",
             "If the gate detected failing sensors, the solid lines (device losing packets) would fall as loss rises. SE-CNN A's gates "
             "are flat; SE-CNN B's react but rise rather than fall, so B's robustness comes from training, "
             "not from switching sensors off.")


def fig_ablation(f1all):
    t = f1all.pivot_table(index=["win", "filter"], columns="norm", values="macro_f1")[["none", "baseline", "all"]]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = np.arange(3)
    for k, ((w, fl), row) in enumerate(t.iterrows()):
        st = dict(color=["#52514e", "#2a78d6"][w == 60], linestyle="-" if fl else "--",
                  marker="o" if fl else "s", markerfacecolor=["#52514e", "#2a78d6"][w == 60] if fl else SURFACE)
        ax.plot(x, row.values, label=f"{w} s, {'filtered' if fl else 'raw'}", **st)
    ax.set_xticks(x, ["None", "Baseline-period\nz-score", "Whole-recording\nz-score"])
    ax.set_ylabel("Macro-F1 (mean of feature models)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "F10", "Pre-processing ablation",
             "Per-subject normalization matters most (+6–7 points); 60 s windows add about 1 point; "
             "filtering changes almost nothing.")


def fig_signal():
    """Methods figure: a packet-loss mask and how each imputation fills it (chest respiration)."""
    d = load_subject(2)["blocks"][1]
    fs = SIGNALS["chest"]["Resp"]
    rng = np.random.default_rng(3)
    masks = draw_packet_masks(d, 0.25, "chest", rng, 3.0)
    x = d[("chest", "Resp")]
    xm = apply_mask(x, fs, masks["chest"])
    miss = np.isnan(xm)
    obs = np.flatnonzero(~miss)
    cubic = xm.copy()
    cubic[miss] = CubicSpline(obs, xm[obs])(np.flatnonzero(miss))
    # pick a representative 30 s stretch: local loss close to the 25 % target, 2-4 separate
    # bursts, received data at both ends (so the gaps are visibly bounded)
    runs = np.flatnonzero(np.diff(np.r_[0, miss.astype(int), 0]))
    starts, ends = runs[::2], runs[1::2]
    W = 30 * fs
    best, a = np.inf, 0
    for a0 in range(0, len(x) - W, fs):
        b0 = a0 + W
        n_gaps = int(np.sum((ends > a0) & (starts < b0)))
        if miss[a0] or miss[b0 - 1] or not 2 <= n_gaps <= 4:
            continue
        score = abs(miss[a0:b0].mean() - 0.25)
        if score < best:
            best, a = score, a0
    b = a + W
    local = miss[a:b].mean()
    t = np.arange(a, b) / fs - a / fs
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    ax = axes[0]
    ax.plot(t, x[a:b], color="#c3c2b7", linewidth=0.9, label="True signal")
    ax.plot(t, np.where(miss[a:b], np.nan, x[a:b]), color=INK, linewidth=0.9, label="Received")
    for s_, e_ in zip(starts, ends):
        if e_ > a and s_ < b:
            ax.axvspan(max(s_, a) / fs - a / fs, min(e_, b) / fs - a / fs, color="#f6d9cc", zorder=0)
    ax.set_title(f"Burst packet loss on chest respiration, subject S2 (shaded = lost packets, {local:.0%} of this window)")
    ax.legend(loc="upper right", ncol=2)
    ax = axes[1]
    ax.plot(t, x[a:b], color="#c3c2b7", linewidth=0.9, label="True signal")
    ax.plot(t, impute(xm, "ffill")[a:b], color="#52514e", linewidth=1.0, label="ffill")
    ax.plot(t, impute(xm, "spline")[a:b], color="#2a78d6", linewidth=1.0, label="PCHIP spline")
    ax.plot(t, cubic[a:b], color="#eb6834", linewidth=1.0, linestyle="--", label="Global cubic spline (overshoots)")
    lo, hi = np.nanmin(x[a:b]), np.nanmax(x[a:b])
    pad = (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    # legend in the title row: the run-1 spline's overshoot leaves no free corner inside the axes
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    ax.set_xlabel("Time (s)")
    for a_ in axes:
        a_.set_yticks([])
        a_.grid(axis="y", visible=False)
    fig.tight_layout()
    save_fig(fig, "F11", "Packet loss and imputation on a real signal",
             "Top: a representative 30 s stretch at the 25% loss setting. Bottom: forward fill holds the last value, PCHIP "
             "bends smoothly within the range of the neighbours, and a global cubic spline swings far "
             "outside it, which is why PCHIP is used.")


def _fmt(v, bold=False):
    if pd.isna(v):
        return "--"
    t = f"{v:.3f}"[1:] if 0 <= v < 1 else f"{v:.2f}"
    return f"\\textbf{{{t}}}" if bold else t


def report_tables(s1, s2, t7):
    """Small hand-shaped tables written straight to LaTeX (\\input by report/)."""
    c = s1.set_index(["model", "sensors"])
    pub = {(m, s): f for m, s, f, _, _ in PUBLISHED}
    # Table: Stage 1 with published numbers
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Method & Chest & Wrist & Both \\", r"\midrule"]
    best = {s: max(c.macro_f1.get((m, s), 0) for m in ORDER) for s in ["chest", "wrist", "both"]}
    for k, m in enumerate(ORDER):
        if k == 3:
            lines.append(r"\midrule")
        cells = []
        for s in ["chest", "wrist", "both"]:
            v = c.macro_f1.get((m, s), np.nan)
            cell = _fmt(v, bold=not pd.isna(v) and abs(v - best[s]) < 1e-9)
            if (m, s) in pub:
                cell += f" \\textit{{({_fmt(pub[(m, s)])})}}"
            cells.append(cell)
        lines.append(f"{label(m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "report_stage1.tex").write_text("\n".join(lines) + "\n")

    # Table: Stage 2 degradation (compact T4): 0 / 25 / 50 % in four settings, ffill
    settings = [("wrist", "wrist"), ("chest", "chest"), ("both", "wrist"), ("both", "all")]
    cols = [0.0, 0.25, 0.50]
    data = {}
    for m in ORDER:
        for sens, scope in settings:
            mean, _ = curve(s2, s1, m, sens, scope)
            data[(m, sens, scope)] = {l: mu for l, mu in zip(LOSSES, mean)}
    lines = [r"\begin{tabular}{@{}l" + "ccc" * 4 + r"@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Wrist-only, wrist loss} & \multicolumn{3}{c}{Chest-only, chest loss}"
             r" & \multicolumn{3}{c}{Chest+wrist, wrist loss} & \multicolumn{3}{c}{Chest+wrist, both lose} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
             "Method & " + " & ".join(["0\\%", "25\\%", "50\\%"] * 4) + r" \\", r"\midrule"]
    bestcol = {(st, l): np.nanmax([data[(m, *st)][l] for m in ORDER]) for st in settings for l in cols}
    for k, m in enumerate(ORDER):
        if k == 3:
            lines.append(r"\midrule")
        cells = []
        for st in settings:
            for l in cols:
                v = data[(m, *st)][l]
                cells.append(_fmt(v, bold=not pd.isna(v) and abs(v - bestcol[(st, l)]) < 1e-9))
        lines.append(f"{label(m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "report_stage2.tex").write_text("\n".join(lines) + "\n")

    # Table: A vs B with Holm-corrected p at 50 % loss
    hp = t7.reset_index().set_index("Comparison")["p (Holm)"]
    rows = [("catboost", "both", "wrist", "keepnan", "CatBoost B vs A, both models, wrist loss, keepnan"),
            ("catboost", "wrist", "wrist", "keepnan", "CatBoost B vs A, wrist models, wrist loss, keepnan"),
            ("dual_cnn_gru", "wrist", "wrist", "ffill", "Dual CNN-GRU B vs A, wrist models, wrist loss, ffill"),
            ("dual_cnn_gru", "chest", "chest", "ffill", "Dual CNN-GRU B vs A, chest models, chest loss, ffill"),
            ("se_cnn", "wrist", "wrist", "ffill", "SE-CNN B vs A, wrist models, wrist loss, ffill"),
            ("se_cnn", "chest", "chest", "ffill", "SE-CNN B vs A, chest models, chest loss, ffill")]
    lines = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{50\% loss} & & \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Model & Sensors (fill) & A & B & A & B & $\Delta$ & $p_\text{Holm}$ \\", r"\midrule"]
    for fam, sens, scope, imp, key in rows:
        a = [m for m in ORDER if MODELS[m] == (fam, "A")][0]
        b = [m for m in ORDER if MODELS[m] == (fam, "B")][0]
        g = lambda m: s2[(s2.model == m) & (s2.sensors == sens) & (s2.scope == scope) & (s2.impute == imp) &
                         (s2.loss == 0.5)].macro_f1.mean()
        la, lb = g(a), g(b)
        p = hp.get(key, np.nan)
        ptxt = "$<$.001" if p < 0.001 else (f"{p:.3f}"[1:] if p < 1 else "1")
        lines.append(f"{FAMILY[fam][0]} & {sens.capitalize()} ({imp}) & {_fmt(c.macro_f1[(a, sens)])} & "
                     f"{_fmt(c.macro_f1[(b, sens)])} & {_fmt(la)} & {_fmt(lb)} & {f"{lb - la:+.3f}".replace("-", "$-$")} & {ptxt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "report_ab.tex").write_text("\n".join(lines) + "\n")

    # Table: accuracy, FNR and FPR, clean (Stage 1) vs 50 % loss on the only device (ffill)
    lines = [r"\begin{tabular}{@{}l" + "cccccc" * 2 + r"@{}}", r"\toprule",
             r" & \multicolumn{6}{c}{Wrist-only, wrist loss} & \multicolumn{6}{c}{Chest-only, chest loss} \\",
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
             r" & \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{50\% loss} & \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{50\% loss} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
             "Method & " + " & ".join(["Acc", "FNR", "FPR"] * 4) + r" \\", r"\midrule"]
    for k, m in enumerate(ORDER):
        if k == 3:
            lines.append(r"\midrule")
        cells = []
        for sens in ["wrist", "chest"]:
            cl = [c[col].get((m, sens), np.nan) for col in ("acc", "fnr", "fpr")]
            q = s2[(s2.model == m) & (s2.sensors == sens) & (s2.scope == sens) & (s2.impute == "ffill") & (s2.loss == 0.5)]
            lo = [q[col].mean() if len(q) else np.nan for col in ("acc", "fnr", "fpr")]
            cells += [_fmt(v) for v in cl + lo]
        lines.append(f"{label(m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "report_errors.tex").write_text("\n".join(lines) + "\n")
    log("report tables: report_stage1.tex, report_stage2.tex, report_ab.tex, report_errors.tex")


# ---------------------------------------------------------------- gallery
def write_gallery():
    css = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#fcfcfb;color:#0b0b0b;
max-width:1100px;margin:24px auto;padding:0 16px;line-height:1.45}h1{font-size:22px}h2{font-size:17px;
margin-top:36px;border-top:1px solid #e4e3df;padding-top:18px}p.cap{color:#52514e;font-size:14px;max-width:820px}
img{max-width:100%;border:1px solid #e4e3df;border-radius:6px;background:#fcfcfb}
table.t{border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
table.t th,table.t td{border-bottom:1px solid #e4e3df;padding:4px 9px;text-align:right}
table.t th{background:#f1f0ed;text-align:center}table.t tbody th{text-align:left}
nav a{margin-right:10px;font-size:13px}code{background:#f1f0ed;padding:1px 4px;border-radius:3px}"""
    nav = " ".join(f'<a href="#{i}">{i}</a>' for _, i, *_ in GALLERY)
    parts = [f"<html><head><meta charset='utf-8'><title>{RUN} analysis</title><style>{css}</style></head><body>",
             f"<h1>Tables and figures: {RUN}</h1>",
             "<p class='cap'>Generated by <code>scripts/analyze.py</code>. Colour = method family (same in every "
             "figure); solid/filled = A variant or literature model, dashed/hollow = B variant. Stage 2 uses ffill "
             "unless stated; error bars = std over 3 seeds. Files: <code>analysis/tables/</code> (md, csv, tex) and "
             "<code>analysis/figures/</code> (png, pdf).</p>", f"<nav>{nav}</nav>"]
    for kind, i, title, cap, body in GALLERY:
        parts.append(f"<h2 id='{i}'>{i}. {title}</h2><p class='cap'>{cap}</p>")
        parts.append(f"<img src='{body}' alt='{title}'>" if kind == "fig" else body)
    parts.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(parts))
    lines = [f"# Tables and figures: {RUN}", "", "Generated by `scripts/analyze.py`. Open `index.html` for "
             "everything on one page.", "", "| ID | Title | File |", "|---|---|---|"]
    for kind, i, title, _, _ in GALLERY:
        f = f"figures/{i}.png" if kind == "fig" else f"tables/{i}.md"
        lines.append(f"| {i} | {title} | [`{f}`]({f}) |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    s1, f1all = stage1()
    s2 = read("stage2.csv")
    tables(s1, f1all, s2)
    t7 = wilcoxon_table(s2)
    gate_table(s2)
    report_tables(s1, s2, t7)
    fig_stage1(s1)
    fig_subjects(s1)
    fig_degradation(s2, s1)
    fig_fnr(s2, s1)
    fig_ab(s2, s1)
    fig_tradeoff(s2, s1)
    fig_imputation(s2)
    fig_redundancy(s2, s1)
    fig_redundancy_curves(s2, s1)
    fig_gates(s2)
    fig_ablation(f1all)
    if (WESAD_DIR / "S2" / "S2.pkl").exists():
        fig_signal()
    else:
        log("figure F11 skipped: it plots a raw signal and needs the WESAD dataset (see README)")
    # gallery order: tables first by id, then figures by id
    GALLERY.sort(key=lambda g: (g[0] != "tab", int("".join(ch for ch in g[1][1:] if ch.isdigit())), g[1]))
    write_gallery()
    log(f"wrote {sum(g[0] == 'tab' for g in GALLERY)} tables and {sum(g[0] == 'fig' for g in GALLERY)} "
        f"figures to {OUT}")


if __name__ == "__main__":
    main()
