"""Raw-signal windows for the deep models.

Per channel: raw -> packet-loss mask -> imputation -> filter -> resample ->
per-subject z-score, then cut into fixed-length windows inside each condition
block. Packet masks are drawn exactly as in the feature pipeline.

Channels are organised in groups; every channel in a group shares one sampling
rate, and each group becomes one input array (e.g. a fast cardiac branch and a
slow EDA/temperature branch).
"""
import numpy as np

from .config import SIGNALS, STRESS_LABEL
from .signal_proc import FILTERS, apply_mask, butter_filter, draw_packet_masks, impute, resample

# Behinaein et al.: ECG at 256 Hz, 5th-order Butterworth high-pass at 0.5 Hz.
BEHINAEIN_ECG = [[(("chest", "ECG"), 256, ("highpass", 0.5, 5))]]
# Wrist adaptation: BVP upsampled to 256 Hz so the same architecture applies.
BEHINAEIN_BVP = [[(("wrist", "BVP"), 256, ("highpass", 0.5, 5))]]


def _ch(device, name, fs):
    """Channel spec using the project's standard filter for that signal."""
    f = FILTERS.get((device, name))
    return ((device, name), fs, (f[0], f[1], 4) if f else None)


# Custom models: fast cardiac branch at 64 Hz, slow branch (EDA, Temp, Resp) at 4 Hz.
FAST_FS, SLOW_FS = 64, 4
CUSTOM_GROUPS = {
    "chest": [[_ch("chest", "ECG", FAST_FS)],
              [_ch("chest", "EDA", SLOW_FS), _ch("chest", "Temp", SLOW_FS), _ch("chest", "Resp", SLOW_FS)]],
    "wrist": [[_ch("wrist", "BVP", FAST_FS)],
              [_ch("wrist", "EDA", SLOW_FS), _ch("wrist", "TEMP", SLOW_FS)]],
    "both": [[_ch("chest", "ECG", FAST_FS), _ch("wrist", "BVP", FAST_FS)],
             [_ch("chest", "EDA", SLOW_FS), _ch("chest", "Temp", SLOW_FS), _ch("chest", "Resp", SLOW_FS),
              _ch("wrist", "EDA", SLOW_FS), _ch("wrist", "TEMP", SLOW_FS)]],
}


def subject_windows(subject_data, groups, win_s=30, step_s=15, loss=0.0, scope="none",
                    impute_method="ffill", seed=0, mean_burst_s=3.0, with_mask=False):
    """Return dict with X (tuple, one (n, n_channels, win_s*fs) array per group),
    y, condition, t0, and miss (n, total_channels) missing fraction per window.

    with_mask=True (loss-aware B models) appends one 0/1 channel per signal
    to each group, marking samples that were imputed (1) rather than received
    (0); a group with k signals then has 2k channels: [signals..., masks...]."""
    rng = np.random.default_rng([subject_data["subject"], seed])
    channels = [c for g in groups for c in g]
    per_block, miss_block, durations = {}, {}, {}
    for label, block in sorted(subject_data["blocks"].items()):
        masks = draw_packet_masks(block, loss, scope, rng, mean_burst_s)
        durations[label] = len(block[("wrist", "EDA")]) / SIGNALS["wrist"]["EDA"]
        sigs, miss = [], []
        for (device, name), target, filt in channels:
            fs = SIGNALS[device][name]
            x = apply_mask(block[(device, name)], fs, masks[device])
            m = np.isnan(x)
            x = impute(x, impute_method)
            if filt is not None:
                btype, cutoff, order = filt
                x = butter_filter(x, fs, btype, cutoff, order=order)
            x = resample(x, fs, target)
            idx = np.minimum((np.arange(len(x)) * fs / target).astype(int), len(m) - 1)
            sigs.append(x)
            miss.append(m[idx])
        per_block[label], miss_block[label] = sigs, miss

    # Per-subject z-score per channel over the whole (possibly corrupted) recording.
    stats = []
    for c in range(len(channels)):
        full = np.concatenate([per_block[lab][c] for lab in per_block])
        stats.append((full.mean(), full.std() + 1e-8))

    Xg = [[] for _ in groups]
    y, cond, t0, miss_out = [], [], [], []
    for label in per_block:
        for t in np.arange(0.0, durations[label] - win_s + 1e-9, step_s):
            c = 0
            ok, parts, mrow = True, [], []
            for g in groups:
                rows, mask_rows = [], []
                for (_, target, _) in g:
                    a, n = int(round(t * target)), int(win_s * target)
                    seg = per_block[label][c][a:a + n]
                    if len(seg) < n:
                        ok = False
                    rows.append((seg - stats[c][0]) / stats[c][1])
                    mseg = miss_block[label][c][a:a + n]
                    mask_rows.append(mseg.astype(np.float32))
                    mrow.append(mseg.mean() if len(seg) else 1.0)
                    c += 1
                parts.append(rows + mask_rows if with_mask else rows)
            if not ok:
                continue
            for gi, rows in enumerate(parts):
                Xg[gi].append(np.stack(rows).astype(np.float32))
            y.append(int(label == STRESS_LABEL))
            cond.append(label)
            t0.append(t)
            miss_out.append(mrow)
    return {"X": tuple(np.stack(x) for x in Xg), "y": np.array(y), "condition": np.array(cond),
            "t0": np.array(t0), "miss": np.array(miss_out)}
