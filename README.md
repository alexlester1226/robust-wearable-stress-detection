# Robust Wearable Stress Detection: Evaluating Sensor Trade-offs and Packet Loss Resilience

Alexander Lester and Aryan Deepak Gunjal, Department of Electrical and Computer
Engineering, Queen's University. ELEC 872: AI and Interactive Systems (Fall 2026).

**Report:** [`report.pdf`](report.pdf)

We benchmark six stress detectors on the [WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection)
dataset (binary stress vs. non-stress, leave-one-subject-out over 15 subjects):

- **Stage 1:** chest, wrist and chest+wrist sensors on clean data.
- **Stage 2:** simulated burst packet loss (5–50 %) on the held-out subject, applied to the wrist only, to one device while the other works, or to both devices.

| Literature (re-implemented) | Ours (each in an A and a B variant) |
|---|---|
| Schmidt et al. 2018: random forest on hand-crafted features | CatBoost on the same features |
| Bobade & Vani 2020: PCA + 12–6–1 ANN | Dual-branch CNN + GRU on raw signals |
| Behinaein et al. 2021: CNN–transformer on raw ECG/BVP | Squeeze-and-excitation (SE) CNN with per-sensor gates |

**A** variants are trained on clean data. **B** variants are trained to expect
missing data: random feature masking for CatBoost, and simulated packet loss
plus a missing-sample mask channel for the two networks.

## Main results

- **Clean data:** our re-implementations match or exceed their published numbers. No method is significantly better than the best literature baseline (Holm-corrected Wilcoxon).
- **Sensor redundancy is the strongest defence:** with a second device, every chest+wrist model stays within 0.03 macro-F1 of its clean score, even at 50 % loss.
- **With a single device, clean-trained networks fail:** they lose up to 0.19 macro-F1, through false alarms or missed stress depending on the model. Loss-aware training (B) keeps wrist-only networks within 0.01–0.02 of their clean score (Holm p ≤ 0.007).
- **SE sensor gates** do not learn to switch off a failing sensor.

All numbers, tables and figures are in [`results/final/analysis/`](results/final/analysis/README.md).
Open `results/final/analysis/index.html` to see everything on one page.

## Repository layout

```
src/                       pipeline code
  wesad.py                 load WESAD, cache per-subject signals
  signal_proc.py           filtering, packet-loss simulation, imputation (ffill / PCHIP / keep NaN)
  features.py              hand-crafted HRV, EDA/SCR, respiration and temperature features
  windows.py               raw-signal windows for the networks (+ missing-sample mask)
  evaluate.py              LOSO loop, per-subject normalization, metrics
  train_deep.py            training loop for the networks (CPU / Apple GPU)
  models/literature.py     Schmidt RF, Bobade ANN, Behinaein transformer
  models/custom.py         CatBoost A/B, Dual CNN-GRU A/B, SE-CNN A/B
  registry.py              every model, its sensors and its training options
  config.py                paths, sampling rates, subjects, which results folder to use
scripts/
  run_all.sh               full pipeline: Stage 1 + Stage 2 for all 9 models
  run_stage1_features.py   Stage 1, feature models (window / filter / normalization sweep)
  run_stage1_deep.py       Stage 1, networks
  run_stage2.py            Stage 2, packet loss (all models)
  extract_features.py      feature tables (cached in data/features/)
  analyze.py               tables, figures and significance tests
  summarize_run.py         short status report of a run
  check_env.py             pre-flight check (data, disk, hardware)
results/final/             results reported in the paper
  stage1_features.csv      Stage 1, feature models (one row per configuration)
  stage1_deep.csv          Stage 1, networks
  stage2.csv               Stage 2 (model × sensors × loss scope × loss rate × imputation × seed)
  predictions/             per-window predictions (used for per-subject tests)
  analysis/                tables (T1–T8, .md/.csv/.tex) and figures (F1–F13, .png/.pdf)
report.pdf                 the final report
```

## Setup

Tested with Python 3.12 on macOS (Apple M1 Pro).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

To regenerate the tables and figures, you don't need the dataset:

```bash
.venv/bin/python -m scripts.analyze
```

This reads `results/final/` and writes `results/final/analysis/`. Only F11, which plots a raw signal, needs the dataset; without it, F11 is skipped and the committed copy is kept.

## Reproducing the experiments

1. Download WESAD from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection).
2. Unpack it so the subject files are at `WESAD/S2/S2.pkl`, …, `WESAD/S17/S17.pkl` in the repository root.
3. Run the full pipeline:

   ```bash
   sh scripts/run_all.sh
   ```

   - It writes to `results/rerun/`, so `results/final/` is never overwritten. Set `RUN=<name>` to use another folder.
   - It takes about 6 h on an M1 Pro. The transformer trains on the Apple GPU (MPS) when one is available.
   - Every step resumes where it stopped, so if the run is interrupted, start it again.
   - Progress: `tail -f results/rerun/logs/run_all.log`. A summary is written to `results/rerun/run_summary.md`.
4. Make the tables and figures for that run:

   ```bash
   RUN=rerun .venv/bin/python -m scripts.analyze
   ```

Feature models are deterministic and reproduce `results/final/` exactly. The
networks are seeded, but GPU and multithreaded CPU training are not bit-exact,
so their numbers can differ slightly between machines.

Each step can also be run on its own:

```bash
.venv/bin/python -m scripts.run_stage1_features --wins 60 --filters filt --norms all
.venv/bin/python -m scripts.run_stage1_deep --models se_cnn --sensors wrist
.venv/bin/python -m scripts.run_stage2 --part features
```

## Evaluation protocol

- **LOSO** over the 15 WESAD subjects. Each fold trains on 14 subjects and tests on the held-out one.
- **Normalization:** features and signals are z-scored per subject. This uses the held-out subject's unlabelled recording; see the report's limitations.
- **Packet loss:** 0.25 s packets are dropped in bursts with an exponential length (mean 3 s) until the target loss rate is reached. Loss is applied only to the test subject, with 3 seeds per condition.
- **Imputation:** forward fill (reported), PCHIP spline, or keeping missing features as NaN.
- **Statistics:** Wilcoxon signed-rank tests on per-subject macro-F1 (15 pairs), Holm-corrected over all 60 tests (`results/final/analysis/tables/T7.md`).

## License

The code is released under the [MIT License](LICENSE). WESAD is not included
and is not covered by this license; download it from UCI and follow its own
terms of use.
