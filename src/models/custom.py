"""The project's three custom architectures.

(1) CatBoost on handcrafted features (native NaN routing for missing features),
    in two variants: trained on clean data only (A) or with random feature
    masking during training (B).
(2) Dual-branch 1D-CNN + GRU: fast cardiac signals and slow EDA/Temp/Resp in
    separate pathways, fused only at the classifier.
(3) 1D-CNN with Squeeze-and-Excitation attention: a per-sensor gate learns how
    much to trust each input channel; gates are exposed for analysis.

Deep models take (x_fast, x_slow): (B, C_fast, win*64) and (B, C_slow, win*4).
"""
import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn


def catboost(seed=0):
    return CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05,
                              auto_class_weights="Balanced", nan_mode="Min",
                              random_seed=seed, thread_count=8, verbose=0,
                              allow_writing_files=False)


class MaskedCatBoost(BaseEstimator, ClassifierMixin):
    """CatBoost trained with random feature masking (Option B).

    The clean training set is kept, plus `n_copies` copies in which features
    are blanked to NaN the way packet loss blanks them at test time ('keepnan'):
    each device's features are dropped together with prob `p_device`, and each
    signal's features with prob `p_signal`. This teaches the NaN routing what a
    missing sensor means; the plain `catboost` model (Option A) never sees NaNs.
    """

    def __init__(self, p_device=0.2, p_signal=0.2, n_copies=1, seed=0):
        self.p_device, self.p_signal, self.n_copies, self.seed = p_device, p_signal, n_copies, seed

    def set_feature_names(self, names):
        self.feature_names = list(names)
        return self

    def _groups(self, n):
        names = getattr(self, "feature_names", None) or [f"x_{i}" for i in range(n)]
        dev = np.array([c.split("_")[0] for c in names])
        sig = np.array(["_".join(c.split("_")[:2]) for c in names])
        return dev, sig

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        dev, sig = self._groups(X.shape[1])
        Xs, ys = [X], [y]
        for _ in range(self.n_copies):
            Xm = X.astype(float, copy=True)
            for groups, p in ((dev, self.p_device), (sig, self.p_signal)):
                for g in np.unique(groups):
                    rows = rng.random(len(X)) < p
                    Xm[np.ix_(rows, groups == g)] = np.nan
            Xs.append(Xm)
            ys.append(y)
        self.model_ = catboost(self.seed).fit(np.vstack(Xs), np.concatenate(ys))
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def masked_catboost(seed=0):
    return MaskedCatBoost(seed=seed)


def _conv(cin, cout, k, pool, stride=1):
    layers = [nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU()]
    if pool > 1:
        layers.append(nn.MaxPool1d(pool))
    return nn.Sequential(*layers)


class DualBranchCNNGRU(nn.Module):
    def __init__(self, n_fast, n_slow, hidden=64, dropout=0.3):
        super().__init__()
        # Fast branch (64 Hz): 3840 samples per 60 s -> 60 steps (1 per second).
        self.fast_cnn = nn.Sequential(_conv(n_fast, 32, 7, 1, stride=4), _conv(32, 64, 5, 4), _conv(64, 64, 5, 4))
        self.fast_gru = nn.GRU(64, hidden, batch_first=True, bidirectional=True)
        # Slow branch (4 Hz): 240 samples per 60 s -> 60 steps.
        self.slow_cnn = nn.Sequential(_conv(n_slow, 16, 5, 2), _conv(16, 32, 5, 2))
        self.slow_gru = nn.GRU(32, hidden // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden + hidden, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))

    @staticmethod
    def _summarise(gru, h):
        _, hn = gru(h.transpose(1, 2))          # hn: (2, B, H) forward/backward
        return torch.cat([hn[0], hn[1]], dim=1)

    def forward(self, x_fast, x_slow):
        f = self._summarise(self.fast_gru, self.fast_cnn(x_fast))
        s = self._summarise(self.slow_gru, self.slow_cnn(x_slow))
        return self.head(torch.cat([f, s], dim=1)).squeeze(-1)


class SEBlock(nn.Module):
    """Standard squeeze-and-excitation over feature channels."""

    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(), nn.Linear(ch // r, ch), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(dim=-1)).unsqueeze(-1)


class SECNN(nn.Module):
    """Per-sensor stems -> sensor-level SE gate -> SE-CNN trunk -> classifier.

    Each input channel (sensor) gets its own small stem producing `feat` maps
    on a common 1-step-per-second grid. The sensor gate squeezes each sensor's
    maps, and an excitation MLP outputs one weight per sensor, so a flat-lined
    or noisy channel can be turned down. `last_gates` holds (B, n_sensors).
    """

    def __init__(self, n_fast, n_slow, feat=16, dropout=0.3, with_mask=False):
        super().__init__()
        self.n_fast, self.n_slow = n_fast, n_slow
        self.n_sensors = n_fast + n_slow
        self.feat = feat
        # Loss-aware B variant: inputs carry a 0/1 imputed-sample mask per
        # sensor after the signals. Each stem then sees [signal, mask], and the
        # gate also receives each sensor's missing fraction in the window, so it
        # can see when a sensor is failing.
        self.with_mask = with_mask
        cin = 2 if with_mask else 1
        self.fast_stems = nn.ModuleList(
            nn.Sequential(_conv(cin, feat, 7, 1, stride=4), _conv(feat, feat, 5, 4), _conv(feat, feat, 5, 4))
            for _ in range(n_fast))
        self.slow_stems = nn.ModuleList(
            nn.Sequential(_conv(cin, feat, 5, 2), _conv(feat, feat, 5, 2)) for _ in range(n_slow))
        n = self.n_sensors
        gate_in = n * feat + (n if with_mask else 0)
        self.gate = nn.Sequential(nn.Linear(gate_in, max(n * 2, 8)), nn.ReLU(),
                                  nn.Linear(max(n * 2, 8), n), nn.Sigmoid())
        self.trunk = nn.Sequential(
            _conv(n * feat, 64, 5, 2), SEBlock(64),
            _conv(64, 64, 5, 2), SEBlock(64),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 1))
        self.last_gates = None

    def _inputs(self, x, n):
        """Per-sensor stem inputs: [signal] or [signal, mask]."""
        if not self.with_mask:
            return [x[:, i:i + 1] for i in range(n)]
        return [x[:, [i, n + i]] for i in range(n)]

    def forward(self, x_fast, x_slow):
        maps = [stem(xi) for stem, xi in zip(self.fast_stems, self._inputs(x_fast, self.n_fast))]
        maps += [stem(xi) for stem, xi in zip(self.slow_stems, self._inputs(x_slow, self.n_slow))]
        T = min(m.shape[-1] for m in maps)
        h = torch.stack([m[..., :T] for m in maps], dim=1)       # (B, S, F, T)
        z = h.mean(dim=-1).flatten(1)
        if self.with_mask:
            miss = torch.cat([x_fast[:, self.n_fast:].mean(-1), x_slow[:, self.n_slow:].mean(-1)], dim=1)
            z = torch.cat([z, miss], dim=1)
        g = self.gate(z)                                          # (B, S)
        self.last_gates = g.detach()
        h = (h * g[:, :, None, None]).flatten(1, 2)              # (B, S*F, T)
        h = self.trunk(h).mean(dim=-1)
        return self.head(h).squeeze(-1)
