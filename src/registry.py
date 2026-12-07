"""All compared methods and their settings in one place.

6 methods: 3 literature re-implementations and 3 of ours. Each of ours has an
A variant (clean training) and a B variant (trained to expect missing data):
catboost / catboost_masked, dual_cnn_gru / dual_cnn_gru_lossaware,
se_cnn / se_cnn_lossaware.
"""
from functools import partial

from .models.custom import SECNN, DualBranchCNNGRU, catboost, masked_catboost
from .models.literature import BehinaeinTransformer, bobade_ann, schmidt_rf
from .windows import BEHINAEIN_BVP, BEHINAEIN_ECG, CUSTOM_GROUPS

# name -> (factory, fill_nan). fill_nan=False keeps NaNs for native handling.
FEATURE_MODELS = {
    "schmidt_rf": (schmidt_rf, True),
    "bobade_ann": (bobade_ann, True),
    "catboost": (catboost, False),               # Option A: clean training only
    "catboost_masked": (masked_catboost, False), # Option B: random feature masking in training
}
FEATURE_WIN = 60          # Stage 2 feature tables use the best Stage 1 window
FEATURE_FILTER = True

# device: the transformer trains ~2.3x faster on the Apple GPU (MPS); the small
# custom CNNs are faster on the CPU. MPS falls back to CPU when unavailable.
_BEHINAEIN = dict(win_s=30, train_step_s=5, test_step_s=15, epochs=30, device="mps",
                  train_kw=dict(lr=1e-4, gamma=0.985, bs=256))
_CUSTOM = dict(win_s=60, train_step_s=10, test_step_s=30, epochs=40, device="cpu",
               train_kw=dict(lr=1e-3, gamma=0.97, bs=64, weight_decay=1e-4))


def _n(groups):
    return len(groups[0]), len(groups[1])


DEEP_MODELS = {
    ("behinaein", "chest"): dict(make_model=partial(BehinaeinTransformer, d_model=1024),
                                 groups=BEHINAEIN_ECG, **_BEHINAEIN),
    ("behinaein", "wrist"): dict(make_model=partial(BehinaeinTransformer, d_model=1024),
                                 groups=BEHINAEIN_BVP, **_BEHINAEIN),
}
for _s, _g in CUSTOM_GROUPS.items():
    DEEP_MODELS[("dual_cnn_gru", _s)] = dict(make_model=partial(DualBranchCNNGRU, *_n(_g)),
                                             groups=_g, **_CUSTOM)
    DEEP_MODELS[("se_cnn", _s)] = dict(make_model=partial(SECNN, *_n(_g)), groups=_g, **_CUSTOM)

# Loss-aware "B" variants, mirroring CatBoost A/B. Same
# architecture and settings as A, plus (1) a 0/1 missing-mask channel per
# signal and (2) training on windows with simulated burst packet loss.
# AUGMENT is fixed in advance (not tuned on LOSO results):
#   copies   corrupted copies of every training subject, besides the clean one
#   loss     each copy's loss rate is drawn uniformly from this range
#   impute   imputation used on the training copies
#   seed     offset so training masks never reuse the Stage 2 test seeds (0-2)
# Each epoch, every training window is taken from one of the clean + corrupted
# versions at random. Only the 14 training subjects are corrupted.
AUGMENT = dict(copies=3, loss=(0.05, 0.50), impute="ffill", seed=1000)
for _s, _g in CUSTOM_GROUPS.items():
    _b = dict(_CUSTOM, with_mask=True, augment=AUGMENT)
    _nf, _ns = _n(_g)
    DEEP_MODELS[("dual_cnn_gru_lossaware", _s)] = dict(
        make_model=partial(DualBranchCNNGRU, 2 * _nf, 2 * _ns), groups=_g, **_b)
    DEEP_MODELS[("se_cnn_lossaware", _s)] = dict(
        make_model=partial(SECNN, _nf, _ns, with_mask=True), groups=_g, **_b)

# Sensor names in the order of SECNN's gate outputs, for plotting attention.
GATE_NAMES = {s: [f"{d}_{n}" for grp in g for ((d, n), _, _) in grp] for s, g in CUSTOM_GROUPS.items()}


def scope_applies(sensors, scope):
    """Skip loss scopes that don't touch any of a model's sensors."""
    return not ((sensors == "chest" and scope == "wrist") or (sensors == "wrist" and scope == "chest"))
