"""Packet-loss simulation, gap imputation, filtering and resampling.

Processing order for one signal block:
    raw -> burst packet-loss mask (NaN) -> imputation -> Butterworth filter -> resample
"""
import numpy as np
from scipy import signal as sps
from scipy.interpolate import PchipInterpolator

PACKET_S = 0.25  # time resolution of the simulated packet stream


# ---------------------------------------------------------------- packet loss
def burst_mask(duration_s, loss, rng, mean_burst_s=3.0):
    """Boolean packet mask (True = dropped) covering `loss` of the duration.

    Bursts have exponentially distributed lengths (mean `mean_burst_s`) and are
    placed at random until the requested fraction of packets is dropped.
    """
    n = int(np.ceil(duration_s / PACKET_S))
    mask = np.zeros(n, dtype=bool)
    target = int(round(loss * n))
    if target == 0:
        return mask
    while mask.sum() < target:
        length = max(1, int(round(rng.exponential(mean_burst_s) / PACKET_S)))
        start = rng.integers(0, n)
        mask[start:start + length] = True
    # Trim the overshoot from the last burst so coverage matches `loss` exactly.
    extra = mask.sum() - target
    if extra > 0:
        mask[np.flatnonzero(mask)[-extra:]] = False
    return mask


def apply_mask(x, fs, packet_mask):
    """Set samples whose packet was dropped to NaN."""
    idx = (np.arange(len(x)) / fs / PACKET_S).astype(int)
    idx = np.minimum(idx, len(packet_mask) - 1)
    out = x.astype(np.float64, copy=True)
    out[packet_mask[idx]] = np.nan
    return out


# ----------------------------------------------------------------- imputation
def impute(x, method):
    """Fill NaN gaps. method: 'ffill' or 'spline' ('keepnan' also forward-fills;
    the caller is responsible for blanking features of heavily-missing windows).

    'spline' is a PCHIP (piecewise cubic Hermite) spline. A single global
    CubicSpline overshoots badly inside multi-second gaps of the 700 Hz chest
    signals (chest ECG std 0.15 -> 1.37); PCHIP is shape-preserving and never
    goes outside the values on either side of a gap.
    """
    missing = np.isnan(x)
    if not missing.any():
        return x
    if missing.all():
        return np.zeros_like(x)
    obs = np.flatnonzero(~missing)
    if method == "spline":
        out = x.copy()
        out[missing] = PchipInterpolator(obs, x[obs])(np.flatnonzero(missing))
        # Hold edges flat instead of extrapolating the spline past the data.
        out[:obs[0]] = x[obs[0]]
        out[obs[-1] + 1:] = x[obs[-1]]
        return out
    # Forward-fill, with back-fill for a gap at the very start.
    idx = np.where(~missing, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = x[idx]
    out[:obs[0]] = x[obs[0]]
    return out


# ------------------------------------------------------------------ filtering
FILTERS = {
    # (device, signal): (btype, cutoff Hz)
    ("chest", "ECG"): ("bandpass", (0.5, 40.0)),
    ("wrist", "BVP"): ("bandpass", (0.5, 8.0)),  # 64 Hz stream: 40 Hz is above Nyquist
    ("chest", "EDA"): ("lowpass", 0.5),
    ("wrist", "EDA"): ("lowpass", 0.5),
    ("chest", "Resp"): ("bandpass", (0.1, 0.35)),
}


def butter_filter(x, fs, btype, cutoff, order=4):
    sos = sps.butter(order, cutoff, btype=btype, fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def resample(x, fs, target_fs):
    if fs == target_fs:
        return x
    from math import gcd
    g = gcd(int(fs), int(target_fs))
    return sps.resample_poly(x, int(target_fs) // g, int(fs) // g)


def draw_packet_masks(block, loss, scope, rng, mean_burst_s=3.0):
    """One packet mask per device. Called in the same order by the feature and
    raw-window pipelines, so a given (subject, seed) gets identical dropouts."""
    from .config import SIGNALS

    lossy = {"none": [], "wrist": ["wrist"], "chest": ["chest"], "all": ["chest", "wrist"]}[scope]
    duration = len(block[("wrist", "EDA")]) / SIGNALS["wrist"]["EDA"]
    # Independent stream per device: the wrist dropout pattern is identical
    # whether or not the chest is also losing packets (asymmetric vs systemic).
    streams = rng.spawn(len(SIGNALS))
    return {d: burst_mask(duration, loss if d in lossy else 0.0, r, mean_burst_s)
            for d, r in zip(SIGNALS, streams)}


def preprocess_block(block, loss=0.0, scope="none", impute_method="ffill",
                     use_filter=True, rng=None, mean_burst_s=3.0):
    """Return ({(device, sig): (signal, fs)}, {(device, sig): missing_mask}).

    scope: which devices lose packets: 'none', 'wrist', 'chest' or 'all'.
    One packet mask is drawn per device, so all channels of a device drop together.
    """
    from .config import SIGNALS, TARGET_FS

    rng = rng if rng is not None else np.random.default_rng(0)
    packet_masks = draw_packet_masks(block, loss, scope, rng, mean_burst_s)

    out, missing = {}, {}
    for (device, name), x in block.items():
        fs = SIGNALS[device][name]
        target = TARGET_FS[(device, name)]
        x = apply_mask(x, fs, packet_masks[device])
        miss = np.isnan(x)
        x = impute(x, impute_method)
        if use_filter and (device, name) in FILTERS:
            btype, cutoff = FILTERS[(device, name)]
            x = butter_filter(x, fs, btype, cutoff)
        x = resample(x, fs, target)
        # Missing mask brought to the target rate by nearest-sample lookup.
        idx = np.minimum((np.arange(len(x)) * fs / target).astype(int), len(miss) - 1)
        out[(device, name)] = (x.astype(np.float64), target)
        missing[(device, name)] = miss[idx]
    return out, missing
