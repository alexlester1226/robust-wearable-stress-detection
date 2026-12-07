"""Load WESAD subject pickles and cache the baseline/stress/amusement blocks.

Each protocol condition in WESAD is a single contiguous segment, so a subject
is stored as one block per condition: {condition_label: {(device, signal): array}}.
Raw (unfiltered) signals are kept at their native rates so that packet-loss
masks can be applied to the raw stream before any preprocessing.
"""
import pickle

import numpy as np

from .config import CACHE_DIR, CHEST_FS, CONDITIONS, SIGNALS, WESAD_DIR


def _load_raw(subject):
    with open(WESAD_DIR / f"S{subject}" / f"S{subject}.pkl", "rb") as f:
        return pickle.load(f, encoding="latin1")


def _condition_spans(labels):
    """Return {label: (start_s, end_s)} for each contiguous condition block."""
    change = np.flatnonzero(np.diff(labels)) + 1
    starts, ends = np.r_[0, change], np.r_[change, len(labels)]
    spans = {}
    for a, b in zip(starts, ends):
        lab = int(labels[a])
        if lab in CONDITIONS:
            if lab in spans:
                raise ValueError(f"condition {lab} appears in more than one block")
            spans[lab] = (a / CHEST_FS, b / CHEST_FS)
    return spans


def build_cache(subject, force=False):
    path = CACHE_DIR / f"S{subject}.pkl"
    if path.exists() and not force:
        return path
    raw = _load_raw(subject)
    spans = _condition_spans(raw["label"])
    blocks = {}
    for lab, (t0, t1) in spans.items():
        block = {}
        for device, sigs in SIGNALS.items():
            for name, fs in sigs.items():
                x = raw["signal"][device][name][:, 0]
                block[(device, name)] = x[int(round(t0 * fs)):int(round(t1 * fs))].astype(np.float32)
        blocks[lab] = block
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"subject": subject, "blocks": blocks}, f)
    return path


def load_subject(subject):
    with open(build_cache(subject), "rb") as f:
        return pickle.load(f)
