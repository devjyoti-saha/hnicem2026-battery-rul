# Hybrid RF-LSTM-XGBoost RUL prognostics for Li-ion batteries

Code and data for the HNICEM 2026 paper *"Hybrid Random Forest-LSTM-XGBoost-Based Remaining Useful
Life Prognostics for Lithium-Ion Batteries"* (D. Saha, M. A. Rosales, Polytechnic University of the
Philippines). Tag `v1.0.0` is the version used for the published results.

## Setup

Python 3.11, CPU only:

```
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` pins the versions of the run reported in the paper (GitHub Actions, Ubuntu).
Other versions or operating systems can change the XGBoost-based numbers by a few tenths of a cycle.

## Data

| Dataset | In this repository | Source |
|---|---|---|
| HNEI, 14 NMC-LCO 18650 cells (2.8 Ah) | `data/HNEI/Final_Database.csv` | HNEI cycling data (Devie *et al.*, *Energies* 11(5):1031, 2018), cycle-level features as published by I. Viñuales. The same 15,064 rows are on Kaggle as `Battery_RUL.csv` (CC0, <https://www.kaggle.com/datasets/ignaciovinuales/battery-remaining-useful-life-rul>), but that copy lacks the `Total time (s)` column used here. |
| NASA PCoE, B0005 B0006 B0007 B0018 (2.0 Ah) | `data/NASA/nasa_<cell>.csv` (one row per discharge cycle) | NASA Ames Prognostics Center of Excellence, "Battery Data Set" (B. Saha, K. Goebel, 2007), <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>. `src/extract_nasa.py` rebuilds the CSVs from `B0005.mat`, `B0006.mat`, `B0007.mat`, `B0018.mat` placed in `data/NASA/`. |

Build the per-cell HNEI files once:

```
python src/prepare_hnei.py      # -> data/HNEI/HNEI_<cell>_features.csv, cells a b c d e f g j l n o p s t
```

## Labels (end-of-life and RUL)

* **HNEI.** The table holds the 14 cells one after another; a new cell starts where `Cycle_Index`
  drops back. The RUL label is the one in the table and equals *last recorded cycle index − cycle
  index*. The last recorded cycle of each cell (1103–1134) is end-of-life (RUL = 0); **no capacity
  threshold is applied**. Each cell has 1051–1081 records because 25–61 cycle indices are missing
  (in 5–12 gaps; cycle 5 is missing in every cell). Labels follow the cycle index.
* **NASA PCoE.** End-of-life is the first discharge cycle whose measured capacity is ≤ the threshold:
  **1.4 Ah** (paper) or **1.5 Ah** (check). RUL = EOL cycle − cycle, clipped at 0, so the EOL cycle
  and every later cycle have RUL = 0 (`run_v2.load_nasa`). At 1.4 Ah, B0007 never reaches the
  threshold (last capacity 1.432 Ah); its last cycle is used as EOL, so its labels are right-censored.

## Features

* HNEI (8 columns): `Discharge Time (s)`, `Decrement 3.6-3.4V (s)`, `Max. Voltage Dischar. (V)`,
  `Min. Voltage Charg. (V)`, `Time at 4.15V (s)`, `Time constant current (s)`, `Charging time (s)`,
  `Total time (s)`.
* NASA (9 columns, `extract_nasa.py`): `capacity` (Ah), `discharge_time` (s, last time stamp),
  `mean_voltage`, `min_voltage`, `max_voltage`, `mean_current`, `mean_temp`, `max_temp`, and
  `time_below_3p2V` = time of the last sample below 3.2 V − time of the first one (0 if none).
  Ambient temperature is constant (24 °C) and dropped.

## Windows and evaluated records

Within a cell, records are sorted by cycle index and numbered 1, 2, …. Window *k* (*k* ≥ 1) holds
the **consecutive records** *k … k+W−1* (W = 10 HNEI, W = 5 NASA) and takes the RUL of its last
record (`run_v2.windows`). On HNEI, consecutive records can skip missing cycle indices. The first
W−1 records of a cell have no full window and are not used (no padding). RF, SVR, XGBoost and the
hybrid's XGBoost stage use the features of that same last record, so **every model is trained and
scored on identical records**: HNEI records 10…end, NASA records 5…end.

## Cell splits

`GroupKFold` on cell identity, so a cell is never in both training and test:

| Dataset | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| HNEI (test cells) | d l t | c j s | b g p | a f o | e n |
| NASA (test cell) | B0018 | B0007 | B0006 | B0005 | – |

The hybrid's out-of-fold LSTM inputs come from a second `GroupKFold` (3 groups) inside the training
cells of each fold.

## Preprocessing and experiment settings (`src/run_v2.py`)

| Config (`--datasets`) | Used for | Clipping |
|---|---|---|
| `hnei_cliplstm` | Table II (main HNEI result) | LSTM inputs clipped to the training cells' 1st–99th percentile; tree/SVR inputs not clipped |
| `hnei`, `hnei_clip`, `hnei_cliplstm` | Table III (ablation) | none / all inputs clipped / LSTM inputs clipped |
| `hnei_clip` | Table V (robustness) | all inputs clipped, so noise σ means the same for every model |
| `nasa_eol14`, `nasa_eol15` | Table IV, NASA text | none (max/median feature ratio ≤ 1.85) |

* All inputs are min–max scaled on the training cells of each fold (after clipping, where used).
  No imputation (no missing values).
* Targets scaled by the largest training RUL of the fold. Reported normalized errors divide by a
  fixed constant: 1133 (HNEI), 167 (NASA 1.4 Ah), 125 (NASA 1.5 Ah).
* RF feature selection: 200 trees; keep features with importance ≥ 0.5 × mean; if fewer than 2
  pass, keep the top 4 (on seed 42 this happened in HNEI fold 0 and NASA 1.4 Ah fold 1; the kept
  features per fold are in `kept_features_seed0` of `results/v2_1/summary_v2.json`).
* LSTM: 1 layer, 48 hidden units, head 48→24→1, Adam lr 1e-3, batch 256, 40 epochs, MSE, no early stopping.
* Hybrid (paper): XGBoost on the RF-selected last-record features + the LSTM's scalar RUL estimate
  (out-of-fold for training rows). 600 trees, depth 5, lr 0.04, subsample 0.9, colsample 0.8, λ = 1.
* Baselines on the same selected features: RF 300 trees; SVR C = 10, RBF; XGBoost "matched"
  (= hybrid settings, the paper's XGBoost) and "orig" (400 trees, depth 5, lr 0.05, subsample 0.9,
  colsample 0.9); "Hybrid (in-sample emb)" feeds the 48-D LSTM hidden state of training rows
  (in-sample) to XGBoost (Table III only).
* Seeds 42, 7, 123, 2024, 31. Paired Wilcoxon signed-rank test over held-out cells, each cell's MAE
  averaged over seeds (14 pairs HNEI, 4 pairs NASA).
* Robustness (seed 42, 3 draws per level, held-out cells perturbed before windowing): Gaussian noise
  σ = 0, 0.01, 0.02, 0.05, 0.10 on scaled features; missing entries 0–30 % (5, 10, 20, 30 %), filled
  by causal forward fill (training median at the first cycle) or by zero.

## Run

```
python src/run_v2.py --out results_v2                         # all configs, 5 seeds (~40 min on CPU)
python src/run_v2.py --datasets nasa_eol14 --seeds 42 --epochs 1 --out smoke   # quick check
python src/nasa_eol_breakdown.py --out results_eol            # NASA before/after EOL, RUL ranges, per-cell curves
python src/make_paper_figs.py --summary results/v2_1/summary_v2.json \
       --eol results/nasa_eol/nasa_eol_breakdown.json --out figs   # paper Figs. 2, 3 and 4 at print size
python src/make_figs_v2.py --summary results/v2_1/summary_v2.json --out results_v2/figures --keys hnei_cliplstm,hnei_clip,nasa_eol14
                                                              # extra plots, e.g. fig_v2_noise_hnei_clip.png = Table V's noise rows
```

## Results in this repository

* `results/v2_1/` — `tables.md` and `summary_v2.json` of the run reported in the paper, with
  per-fold and per-cell errors. Paper "Hybrid" = `Hybrid (OOF stack)`, paper "XGBoost" =
  `XGBoost (matched)`.
* `results/nasa_eol/` — NASA errors on all records vs. records before end-of-life only, by RUL range
  and per cell, and per-cell prediction curves (`nasa_curves_eol14.png`, `nasa_curves_eol15.png`)
  for both thresholds. Run details in `RUN.txt`; its all-record numbers equal the paper's.
* `results/paper_figures/` — paper Figs. 2 (`fig_rfimp_hnei.png`), 3 (`fig_bench_hnei.png`) and
  4 (`fig_nasa_curves.png`), as produced by `src/make_paper_figs.py`.

## License

Code: MIT (`LICENSE`). Data: HNEI table as published by its author (Kaggle copy CC0); NASA PCoE data
are a U.S. Government work.
