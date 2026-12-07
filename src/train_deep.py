"""LOSO training / evaluation for raw-signal deep models.

Each fold trains on clean windows of 14 subjects and saves its weights, so
Stage 2 (test-time packet loss) only re-runs inference on the held-out subject.
Models take one input per channel group: model(x_group0, x_group1, ...).
"""
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import RESULTS_DIR, SUBJECTS
from .evaluate import metrics
from .log import Progress, fmt_metrics, fmt_time, log
from .wesad import load_subject
from .windows import subject_windows

CKPT_DIR = RESULTS_DIR / "checkpoints"

# NNPACK makes 1D convolutions ~4x slower on Apple CPUs; use the default backend.
torch.backends.nnpack.set_flags(False)


def resolve_device(device):
    """'mps' (Apple GPU) falls back to 'cpu' when the GPU is unavailable."""
    if device == "mps" and not torch.backends.mps.is_available():
        return "cpu"
    return device


def load_fold(make_model, path, device="cpu"):
    model = make_model()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(resolve_device(device))


def _device_of(model):
    return next(model.parameters()).device


def _batches(X, y, bs, shuffle, rng=None, device="cpu", versions=False):
    """versions=True: each X array is (V, n, ...) holding V versions of every
    window (clean + corrupted copies); each window's version is drawn at random."""
    idx = rng.permutation(len(y)) if shuffle else np.arange(len(y))
    for a in range(0, len(y), bs):
        b = idx[a:a + bs]
        if versions:
            v = rng.integers(X[0].shape[0], size=len(b))
            xs = tuple(x[v, b] for x in X)
        else:
            xs = tuple(x[b] for x in X)
        yield (tuple(torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in xs),
               torch.from_numpy(y[b]).float().to(device))


def train_fold(make_model, X, y, epochs=30, lr=1e-4, gamma=0.985, bs=256, weight_decay=0.0,
               seed=0, device="cpu", log=None, versions=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_device(device)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    # Weighted BCE for the stress / non-stress imbalance.
    pos_weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32,
                              device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for ep in range(epochs):
        t = time.time()
        model.train()
        total = 0.0
        for xb, yb in _batches(X, y, bs, True, rng, device, versions):
            opt.zero_grad()
            loss = loss_fn(model(*xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        if not np.isfinite(total):
            raise FloatingPointError(f"training loss became {total} at epoch {ep + 1}")
        lr_now = sched.get_last_lr()[0]
        sched.step()
        if log:
            log(f"      epoch {ep + 1:>2}/{epochs}  loss {total / len(y):.4f}  "
                f"lr {lr_now:.2e}  ({time.time() - t:.1f}s)")
    return model


@torch.no_grad()
def predict(model, X, bs=512):
    """Return (probabilities, per-window sensor gates or None)."""
    model.eval()
    probs, gates = [], []
    for xb, _ in _batches(X, np.zeros(len(X[0])), bs, False, device=_device_of(model)):
        probs.append(torch.sigmoid(model(*xb)).cpu().numpy())
        if getattr(model, "last_gates", None) is not None:
            gates.append(model.last_gates.cpu().numpy())
    return np.concatenate(probs), (np.concatenate(gates) if gates else None)


def _train_scopes(groups):
    """Loss scopes used for training copies: every way the model's devices can fail."""
    devices = {d for g in groups for ((d, _), _, _) in g}
    return ["wrist", "chest", "all"] if len(devices) > 1 else ["all"]


def _training_windows(subject, data, groups, win_s, step_s, with_mask, augment, log):
    """Clean windows, plus (loss-aware models) corrupted copies stacked as versions."""
    w = subject_windows(data, groups, win_s, step_s, with_mask=with_mask)
    if not augment:
        return w
    rng = np.random.default_rng([subject, augment["seed"]])
    scopes = _train_scopes(groups)
    versions, desc = [w["X"]], []
    for k in range(augment["copies"]):
        loss = float(rng.uniform(*augment["loss"]))
        scope = scopes[rng.integers(len(scopes))]
        c = subject_windows(data, groups, win_s, step_s, loss=loss, scope=scope,
                            impute_method=augment["impute"], seed=augment["seed"] + k,
                            with_mask=with_mask)
        assert np.array_equal(c["t0"], w["t0"]), "corrupted copy windows must align with clean ones"
        versions.append(c["X"])
        desc.append(f"{scope} {loss:.2f}")
    log(f"      S{subject}: clean + {len(desc)} corrupted copies ({', '.join(desc)})")
    w["X"] = tuple(np.stack([v[g] for v in versions]) for g in range(len(groups)))
    return w


def run_loso(name, make_model, groups, win_s=30, train_step_s=5, test_step_s=15, epochs=30,
             train_kw=None, seed=0, subjects=SUBJECTS, device="cpu", log=log,
             with_mask=False, augment=None):
    """Train one model per held-out subject; save checkpoints and clean-test
    predictions. Returns the per-window prediction DataFrame.

    A variants train on clean windows only. Loss-aware B variants (augment set)
    train on clean + corrupted copies of the training subjects' windows and see
    a missing-mask channel (with_mask). The held-out subject is never corrupted
    here: Stage 1 always tests on clean data."""
    torch.set_num_threads(8)
    ckpt = CKPT_DIR / name
    ckpt.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in make_model().parameters())
    log(f"{name}: device={resolve_device(device)} params={n_params:,} window={win_s}s "
        f"train_step={train_step_s}s test_step={test_step_s}s epochs={epochs} {train_kw or {}}"
        f"{f' mask channels, loss-aware training {augment}' if augment else ''}")
    data = {s: load_subject(s) for s in SUBJECTS}
    train_w = None
    preds = []
    progress = Progress(len(subjects))
    for i, s in enumerate(subjects):
        t = time.time()
        path = ckpt / f"S{s}.pt"
        log(f"  fold {i + 1}/{len(subjects)}: test subject S{s}")
        if path.exists():
            log(f"    checkpoint found ({path.name}), skipping training")
            model = load_fold(make_model, path, device)
        else:
            if train_w is None:
                tw = time.time()
                train_w = {o: _training_windows(o, data[o], groups, win_s, train_step_s,
                                                with_mask, augment, log) for o in SUBJECTS}
                log(f"    built training windows for all subjects ({fmt_time(time.time() - tw)})")
            others = [o for o in SUBJECTS if o != s]
            ax = 1 if augment else 0      # versions are stacked on axis 0
            X = tuple(np.concatenate([train_w[o]["X"][g] for o in others], axis=ax)
                      for g in range(len(groups)))
            y = np.concatenate([train_w[o]["y"] for o in others])
            log(f"    training on {len(others)} subjects (S{s} excluded): {len(y)} windows, "
                f"{y.mean():.0%} stress, input shapes {[x.shape[1 + ax:] for x in X]}"
                f"{f', {X[0].shape[0]} versions per window' if augment else ''}")
            model = train_fold(make_model, X, y, epochs=epochs, seed=seed, device=device,
                               log=log, versions=bool(augment), **(train_kw or {}))
            # Saved on CPU so checkpoints load on any machine.
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
        te = subject_windows(data[s], groups, win_s, test_step_s, with_mask=with_mask)
        p = _pred_frame(s, te, *predict(model, te["X"]))
        preds.append(p)
        log(f"    S{s} test ({len(p)} windows, {p['label'].mean():.0%} stress): "
            f"{fmt_metrics(metrics(p['label'], p['pred']))}  fold time {fmt_time(time.time() - t)} "
            f"{progress.step()}")
    return pd.concat(preds, ignore_index=True)


def evaluate_corrupted(name, make_model, groups, loss, scope, impute_method, seed=0,
                       win_s=30, test_step_s=15, subjects=SUBJECTS, data=None, device="cpu",
                       with_mask=False):
    """Stage 2: load each fold's clean-trained model, test on corrupted held-out data."""
    torch.set_num_threads(8)
    preds = []
    for s in subjects:
        model = load_fold(make_model, CKPT_DIR / name / f"S{s}.pt", device)
        sd = data[s] if data else load_subject(s)
        te = subject_windows(sd, groups, win_s, test_step_s, loss=loss, scope=scope,
                             impute_method=impute_method, seed=seed, with_mask=with_mask)
        preds.append(_pred_frame(s, te, *predict(model, te["X"])))
    return pd.concat(preds, ignore_index=True)


def _pred_frame(s, te, prob, gates=None):
    df = pd.DataFrame({"subject": s, "condition": te["condition"], "t0": te["t0"],
                       "label": te["y"], "prob": prob, "pred": (prob >= 0.5).astype(int)})
    if gates is not None:
        for i in range(gates.shape[1]):
            df[f"gate_{i}"] = gates[:, i]
    return df
