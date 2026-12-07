"""Re-implementations of the three literature methods.

[1] Schmidt et al. (2018), ICMI — Random Forest on handcrafted features.
[2] Bobade & Vani (2020), ICIRCA — feed-forward ANN on handcrafted features.
[3] Behinaein et al. (2021), ISWC — CNN + transformer on raw ECG (see BehinaeinTransformer).
"""
import math

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn


def schmidt_rf(seed=0):
    # Schmidt et al.: 100 trees, min_samples_split=20, entropy criterion.
    return RandomForestClassifier(n_estimators=100, min_samples_split=20,
                                  criterion="entropy", n_jobs=-1, random_state=seed)


class BobadeMLP(BaseEstimator, ClassifierMixin):
    """Binary ANN from Bobade & Vani (Fig. 2): Dense 12 -> Dropout 0.25 -> Dense 6
    -> Dense 1 (sigmoid). Activations, epochs and batch size are not given in the
    paper; ReLU and Keras defaults (Adam 1e-3, batch 32) are used."""

    def __init__(self, epochs=50, batch_size=32, lr=1e-3, seed=0):
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net_ = nn.Sequential(nn.Linear(X.shape[1], 12), nn.ReLU(), nn.Dropout(0.25),
                                  nn.Linear(12, 6), nn.ReLU(), nn.Linear(6, 1))
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        self.net_.train()
        for _ in range(self.epochs):
            for b in np.array_split(rng.permutation(len(y)), max(1, len(y) // self.batch_size)):
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(self.net_(Xt[b]).squeeze(-1), yt[b]).backward()
                opt.step()
        self.classes_ = np.array([0, 1])
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net_.eval()
        p = torch.sigmoid(self.net_(torch.tensor(X, dtype=torch.float32)).squeeze(-1)).numpy()
        return np.column_stack([1 - p, p])


def bobade_ann(seed=0):
    # Bobade & Vani binary pipeline: PCA (20 components, full SVD) -> StandardScaler -> ANN.
    return make_pipeline(PCA(n_components=20, svd_solver="full", random_state=seed),
                         StandardScaler(), BobadeMLP(seed=seed))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):  # x: (B, T, D)
        return x + self.pe[: x.size(1)]


class BehinaeinTransformer(nn.Module):
    """CNN front-end + transformer encoder + FC head (Behinaein et al., 2021).

    Input: (B, 1, 7680) — 30 s of ECG at 256 Hz, high-passed at 0.5 Hz and
    z-scored per subject. Conv1 64@k64/s8 and Conv2 128@k32/s4 with ReLU and
    max-pooling, sinusoidal positional encoding, 4-head encoder with d_ff 512,
    FC 512-256-1 with dropout 0.5. Pooling size, the projection to d_model and
    the number of encoder blocks are not given in the paper (our choices).
    """

    def __init__(self, d_model=1024, n_heads=4, d_ff=512, n_layers=1, dropout=0.1,
                 in_len=7680, pool=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=64, stride=8), nn.ReLU(), nn.MaxPool1d(pool),
            nn.Conv1d(64, 128, kernel_size=32, stride=4), nn.ReLU(), nn.MaxPool1d(pool),
        )
        with torch.no_grad():
            seq_len = self.conv(torch.zeros(1, 1, in_len)).shape[-1]
        self.proj = nn.Linear(128, d_model)
        self.pos = PositionalEncoding(d_model, max_len=seq_len)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_len * d_model, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)        # (B, T, 128)
        h = self.encoder(self.pos(self.proj(h)))
        return self.head(h).squeeze(-1)         # logits; sigmoid applied in the loss
