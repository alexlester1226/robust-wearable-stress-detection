"""Window-level handcrafted features (HRV, EDA/SCR, respiration, temperature).

Beat and SCR detection run once on the whole preprocessed block; each window
then summarises the events and samples that fall inside it.
"""
import warnings

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.ndimage import median_filter

from .config import STRESS_LABEL
from .signal_proc import preprocess_block

NAN_MISSING_THRESHOLD = 0.5  # 'keepnan' imputation: blank a signal's features above this


# ------------------------------------------------------------ event detection
def _beat_times(x, fs, kind):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "ecg":
                _, info = nk.ecg_peaks(x, sampling_rate=fs)
                peaks = info["ECG_R_Peaks"]
            else:
                peaks = nk.ppg_findpeaks(x, sampling_rate=fs)["PPG_Peaks"]
    except Exception:
        peaks = np.array([], dtype=int)
    return np.asarray(peaks, dtype=float) / fs


def _scr_events(x, fs):
    """Return (tonic signal, SCR peak times, SCR amplitudes)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comp = nk.eda_phasic(x, sampling_rate=fs, method="highpass")
            _, info = nk.eda_peaks(comp["EDA_Phasic"].values, sampling_rate=fs)
        peaks = np.asarray(info["SCR_Peaks"], dtype=float)
        amps = np.asarray(info["SCR_Amplitude"], dtype=float)
        keep = ~np.isnan(peaks)
        return comp["EDA_Tonic"].values, peaks[keep] / fs, amps[keep]
    except Exception:
        return x, np.array([]), np.array([])


# ----------------------------------------------------------- window features
def _hrv(beats):
    nan = dict.fromkeys(["hr_mean", "hr_std", "rmssd", "sdnn", "pnn50", "lf", "hf", "lf_hf"], np.nan)
    if len(beats) < 4:
        return nan
    rr = np.diff(beats)
    t = beats[1:]
    ok = (rr > 0.3) & (rr < 2.0)  # 30-200 bpm
    rr, t = rr[ok], t[ok]
    if len(rr) >= 5:
        # Ectopic/artifact rejection: drop intervals >20% off the local median.
        local = median_filter(rr, size=5, mode="nearest")
        ok = np.abs(rr - local) < 0.2 * local
        rr, t = rr[ok], t[ok]
    if len(rr) < 3:
        return nan
    hr = 60.0 / rr
    d = np.diff(rr)
    out = {
        "hr_mean": hr.mean(), "hr_std": hr.std(),
        "rmssd": np.sqrt(np.mean(d ** 2)) if len(d) else np.nan,
        "sdnn": rr.std(), "pnn50": np.mean(np.abs(d) > 0.05) if len(d) else np.nan,
        "lf": np.nan, "hf": np.nan, "lf_hf": np.nan,
    }
    # Frequency domain: RR series resampled to 4 Hz, Welch PSD.
    if len(rr) >= 8 and t[-1] - t[0] > 20:
        grid = np.arange(t[0], t[-1], 0.25)
        rr_i = np.interp(grid, t, rr)
        f, p = sps.welch(rr_i - rr_i.mean(), fs=4.0, nperseg=min(len(grid), 256))
        lf = np.trapezoid(p[(f >= 0.04) & (f < 0.15)], f[(f >= 0.04) & (f < 0.15)])
        hf = np.trapezoid(p[(f >= 0.15) & (f < 0.4)], f[(f >= 0.15) & (f < 0.4)])
        out.update(lf=lf, hf=hf, lf_hf=lf / hf if hf > 0 else np.nan)
    return out


def _stats(x):
    t = np.arange(len(x))
    slope = np.polyfit(t, x, 1)[0] if len(x) > 1 else np.nan
    return {"mean": x.mean(), "std": x.std(), "min": x.min(), "max": x.max(), "slope": slope}


def _eda(tonic_w, scr_t, scr_amp, raw_w, win_s):
    out = {f"scl_{k}": v for k, v in _stats(tonic_w).items()}
    out.update({f"raw_{k}": v for k, v in _stats(raw_w).items() if k in ("mean", "std")})
    out["scr_rate"] = len(scr_t) / win_s * 60.0
    out["scr_amp_mean"] = scr_amp.mean() if len(scr_amp) else 0.0
    out["scr_amp_sum"] = scr_amp.sum() if len(scr_amp) else 0.0
    return out


def _resp(x, fs):
    f, p = sps.welch(x - x.mean(), fs=fs, nperseg=min(len(x), int(fs * 30)))
    band = (f >= 0.1) & (f <= 0.7)
    rate = f[band][np.argmax(p[band])] * 60.0 if band.any() else np.nan
    return {"rate": rate, "std": x.std(), "range": np.ptp(x)}


# ------------------------------------------------------------------- driver
def block_features(sigs, missing, label, win_s, impute_method):
    """Feature rows for one condition block of one subject."""
    dur = len(sigs[("wrist", "EDA")][0]) / sigs[("wrist", "EDA")][1]
    events = {}
    for key, (x, fs) in sigs.items():
        if key[1] in ("ECG", "BVP"):
            events[key] = _beat_times(x, fs, "ecg" if key[1] == "ECG" else "ppg")
        elif key[1] == "EDA":
            events[key] = _scr_events(x, fs)

    rows = []
    step = win_s / 2.0  # 50% overlap
    for t0 in np.arange(0.0, dur - win_s + 1e-9, step):
        t1 = t0 + win_s
        row = {"condition": label, "label": int(label == STRESS_LABEL), "t0": t0}
        for (device, name), (x, fs) in sigs.items():
            a, b = int(t0 * fs), int(t1 * fs)
            xw = x[a:b]
            prefix = f"{device}_{name.lower()}"
            miss = missing[(device, name)][a:b].mean()
            row[f"meta_miss_{prefix}"] = miss
            if name in ("ECG", "BVP"):
                bt = events[(device, name)]
                feats = _hrv(bt[(bt >= t0) & (bt < t1)])
            elif name == "EDA":
                tonic, st, sa = events[(device, name)]
                sel = (st >= t0) & (st < t1)
                feats = _eda(tonic[a:b], st[sel], sa[sel], xw, win_s)
            elif name == "Resp":
                feats = _resp(xw, fs)
            else:  # temperature
                feats = _stats(xw)
            if impute_method == "keepnan" and miss > NAN_MISSING_THRESHOLD:
                feats = dict.fromkeys(feats, np.nan)
            row.update({f"{prefix}_{k}": v for k, v in feats.items()})
        rows.append(row)
    return rows


def subject_features(subject_data, win_s=60, loss=0.0, scope="none",
                     impute_method="ffill", use_filter=True, seed=0):
    rng = np.random.default_rng([subject_data["subject"], seed])
    rows = []
    for label, block in sorted(subject_data["blocks"].items()):
        sigs, missing = preprocess_block(block, loss=loss, scope=scope,
                                         impute_method=impute_method,
                                         use_filter=use_filter, rng=rng)
        rows += block_features(sigs, missing, label, win_s, impute_method)
    df = pd.DataFrame(rows)
    df.insert(0, "subject", subject_data["subject"])
    return df
