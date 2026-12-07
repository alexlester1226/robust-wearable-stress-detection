"""Leave-one-subject-out (LOSO) evaluation for feature-based models.

Train on the clean feature table of 14 subjects, test on the held-out subject's
table, which may come from a packet-loss run (test-time-only corruption).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

SENSOR_SETS = {
    "chest": ("chest_",),
    "wrist": ("wrist_",),
    "both": ("chest_", "wrist_"),
}


def feature_cols(df, sensors):
    return [c for c in df.columns if c.startswith(SENSOR_SETS[sensors])]


def zscore_by_subject(df, cols, mode="all"):
    """Per-subject z-score. mode='all' uses all of a subject's windows,
    'baseline' only their baseline-condition windows (calibration period),
    'none' leaves features unchanged. No labels of the stress task are used."""
    out = df.copy()  # always a copy: callers fill NaNs in place afterwards
    if mode == "none":
        return out
    for s, idx in df.groupby("subject").groups.items():
        ref = df.loc[idx]
        if mode == "baseline":
            ref = ref[ref["condition"] == 1]
        mu = ref[cols].mean()
        sd = ref[cols].std().replace(0, np.nan).fillna(1.0)
        out.loc[idx, cols] = (df.loc[idx, cols] - mu) / sd
    return out


def metrics(y, yp):
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return {
        "acc": accuracy_score(y, yp),
        "macro_f1": f1_score(y, yp, average="macro", zero_division=0),
        "stress_f1": f1_score(y, yp, zero_division=0),
        "fnr": fn / (fn + tp) if fn + tp else np.nan,
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
    }


def summarize(pred_df):
    """Pooled metrics over all test windows, plus mean/std of per-subject macro-F1."""
    pooled = metrics(pred_df["label"].values, pred_df["pred"].values)
    per_subj = pred_df.groupby("subject").apply(
        lambda g: f1_score(g["label"], g["pred"], average="macro", zero_division=0),
        include_groups=False)
    pooled["subj_f1_mean"] = per_subj.mean()
    pooled["subj_f1_std"] = per_subj.std()
    return pooled


def loso_features(make_model, train_df, test_df=None, sensors="both",
                  norm="all", fill_nan=True):
    """Run LOSO with a sklearn-style model factory. Returns per-window predictions.

    fill_nan: replace remaining NaNs with 0 (= the subject mean after z-scoring);
    set False for models with native missing-value handling (CatBoost).
    """
    test_df = train_df if test_df is None else test_df
    return loso_features_multi(make_model, train_df, {"test": test_df}, sensors, norm, fill_nan)["test"]


def loso_features_multi(make_model, train_df, test_dfs, sensors="both", norm="all", fill_nan=True):
    """Like loso_features, but each fold's model is trained once and tested on
    every table in test_dfs ({key: df}). Returns {key: predictions}."""
    cols = feature_cols(train_df, sensors)
    tr_all = zscore_by_subject(train_df, cols, norm)
    te_all = {k: zscore_by_subject(df, cols, norm) for k, df in test_dfs.items()}
    if fill_nan:
        tr_all[cols] = tr_all[cols].fillna(0.0)
        for df in te_all.values():
            df[cols] = df[cols].fillna(0.0)

    preds = {k: [] for k in test_dfs}
    for s in sorted(train_df["subject"].unique()):
        tr = tr_all[tr_all["subject"] != s]
        model = make_model()
        if hasattr(model, "set_feature_names"):
            model.set_feature_names(cols)
        model.fit(tr[cols].values, tr["label"].values)
        for k, df in te_all.items():
            te = df[df["subject"] == s]
            prob = model.predict_proba(te[cols].values)[:, 1]
            preds[k].append(pd.DataFrame({
                "subject": s, "condition": te["condition"].values, "t0": te["t0"].values,
                "label": te["label"].values, "prob": prob, "pred": (prob >= 0.5).astype(int),
            }))
    return {k: pd.concat(v, ignore_index=True) for k, v in preds.items()}
