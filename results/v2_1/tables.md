# v2 results (fixed pipeline)

Changes vs paper: OOF stacking of the LSTM prediction, matched XGBoost budget, fold-wise target scale, multi-seed, coupled all-fold robustness. Normalized errors = cycles / global max RUL (reporting only).

### HNEI (14 cells, 5-fold)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.140 ± 0.000 | 0.220 | 0.286 ± 0.000 [0.486] | 159.0 ± 0.0 [78.7] |
| RandomForest | 0.036 ± 0.000 | 0.050 | 0.967 ± 0.000 [0.011] | 40.8 ± 0.0 [7.2] |
| LSTM | 0.201 ± 0.001 | 0.235 | 0.217 ± 0.004 [0.405] | 227.2 ± 0.7 [99.2] |
| XGBoost (orig) | 0.037 ± 0.001 | 0.053 | 0.963 ± 0.001 [0.013] | 42.0 ± 0.8 [10.4] |
| XGBoost (matched) | 0.037 ± 0.001 | 0.053 | 0.964 ± 0.001 [0.013] | 41.9 ± 0.6 [10.2] |
| Hybrid (in-sample emb) | 0.033 ± 0.000 | 0.046 | 0.973 ± 0.000 [0.009] | 36.9 ± 0.1 [7.2] |
| Hybrid (OOF stack) | 0.052 ± 0.017 | 0.073 | 0.922 ± 0.047 [0.038] | 59.4 ± 19.0 [20.2] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 14 | +16.82 | 0/14 | 0.0001 |
| Hybrid(OOF stack) vs RandomForest | 14 | +18.36 | 2/14 | 0.0009 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 14 | +22.10 | 0/14 | 0.0001 |
| XGBoost(matched) vs XGBoost(orig) | 14 | -0.17 | 10/14 | 0.0295 |

#### HNEI (14 cells, 5-fold) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.937 | 0.048 | 0.937 | 0.048 | 0.937 | 0.048 |
| σ=0.01 / 5% | -0.594 | 0.280 | 0.936 | 0.048 | 0.882 | 0.061 |
| σ=0.02 / 10% | -0.706 | 0.289 | 0.936 | 0.048 | 0.807 | 0.075 |
| σ=0.05 / 20% | -0.884 | 0.309 | 0.937 | 0.048 | 0.627 | 0.106 |
| σ=0.10 / 30% | -1.064 | 0.328 | 0.935 | 0.049 | 0.394 | 0.140 |

#### HNEI (14 cells, 5-fold) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.963 | 0.037 | 0.963 | 0.037 | 0.963 | 0.037 |
| σ=0.01 / 5% | -0.431 | 0.275 | 0.963 | 0.037 | 0.929 | 0.047 |
| σ=0.02 / 10% | -0.461 | 0.277 | 0.963 | 0.037 | 0.892 | 0.058 |
| σ=0.05 / 20% | -0.511 | 0.283 | 0.964 | 0.037 | 0.809 | 0.079 |
| σ=0.10 / 30% | -0.546 | 0.287 | 0.963 | 0.037 | 0.706 | 0.102 |

#### HNEI (14 cells, 5-fold) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.967 | 0.036 | 0.967 | 0.036 | 0.967 | 0.036 |
| σ=0.01 / 5% | -0.698 | 0.299 | 0.966 | 0.036 | 0.896 | 0.050 |
| σ=0.02 / 10% | -0.789 | 0.307 | 0.965 | 0.036 | 0.825 | 0.063 |
| σ=0.05 / 20% | -0.836 | 0.311 | 0.963 | 0.037 | 0.660 | 0.091 |
| σ=0.10 / 30% | -0.843 | 0.313 | 0.961 | 0.037 | 0.485 | 0.120 |

#### HNEI (14 cells, 5-fold) — robustness, LSTM, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.218 | 0.200 | 0.218 | 0.200 | 0.218 | 0.200 |
| σ=0.01 / 5% | 0.207 | 0.204 | 0.206 | 0.202 | 0.122 | 0.218 |
| σ=0.02 / 10% | 0.177 | 0.212 | 0.197 | 0.203 | 0.010 | 0.234 |
| σ=0.05 / 20% | -0.009 | 0.239 | 0.190 | 0.204 | -0.183 | 0.256 |
| σ=0.10 / 30% | -0.516 | 0.286 | 0.169 | 0.206 | -0.397 | 0.277 |


### HNEI, all inputs clipped to train 1-99th pct

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.048 ± 0.001 | 0.062 | 0.949 ± 0.000 [0.021] | 54.7 ± 0.7 [14.2] |
| RandomForest | 0.038 ± 0.000 | 0.057 | 0.958 ± 0.000 [0.015] | 43.5 ± 0.2 [8.1] |
| LSTM | 0.045 ± 0.001 | 0.055 | 0.959 ± 0.002 [0.021] | 50.5 ± 1.7 [15.5] |
| XGBoost (orig) | 0.038 ± 0.001 | 0.056 | 0.960 ± 0.001 [0.018] | 43.0 ± 0.8 [11.3] |
| XGBoost (matched) | 0.038 ± 0.001 | 0.056 | 0.959 ± 0.001 [0.017] | 43.0 ± 0.6 [10.9] |
| Hybrid (in-sample emb) | 0.034 ± 0.000 | 0.047 | 0.972 ± 0.001 [0.009] | 38.5 ± 0.5 [6.8] |
| Hybrid (OOF stack) | 0.035 ± 0.000 | 0.047 | 0.972 ± 0.000 [0.009] | 39.1 ± 0.3 [5.8] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 14 | -4.21 | 10/14 | 0.0166 |
| Hybrid(OOF stack) vs RandomForest | 14 | -4.52 | 11/14 | 0.0052 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 14 | +0.58 | 6/14 | 0.4263 |
| XGBoost(matched) vs XGBoost(orig) | 14 | -0.06 | 8/14 | 0.5016 |

#### HNEI, all inputs clipped to train 1-99th pct — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.971 | 0.035 | 0.971 | 0.035 | 0.971 | 0.035 |
| σ=0.01 / 5% | 0.849 | 0.085 | 0.967 | 0.036 | 0.960 | 0.040 |
| σ=0.02 / 10% | 0.860 | 0.082 | 0.965 | 0.037 | 0.949 | 0.045 |
| σ=0.05 / 20% | 0.826 | 0.091 | 0.952 | 0.039 | 0.908 | 0.060 |
| σ=0.10 / 30% | 0.703 | 0.116 | 0.952 | 0.040 | 0.820 | 0.086 |

#### HNEI, all inputs clipped to train 1-99th pct — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.959 | 0.038 | 0.959 | 0.038 | 0.959 | 0.038 |
| σ=0.01 / 5% | 0.498 | 0.158 | 0.959 | 0.038 | 0.906 | 0.051 |
| σ=0.02 / 10% | 0.466 | 0.163 | 0.958 | 0.039 | 0.843 | 0.065 |
| σ=0.05 / 20% | 0.401 | 0.172 | 0.957 | 0.039 | 0.693 | 0.093 |
| σ=0.10 / 30% | 0.246 | 0.194 | 0.955 | 0.039 | 0.500 | 0.125 |

#### HNEI, all inputs clipped to train 1-99th pct — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.958 | 0.039 | 0.958 | 0.039 | 0.958 | 0.039 |
| σ=0.01 / 5% | -0.012 | 0.209 | 0.956 | 0.039 | 0.927 | 0.045 |
| σ=0.02 / 10% | -0.033 | 0.211 | 0.954 | 0.039 | 0.879 | 0.054 |
| σ=0.05 / 20% | 0.099 | 0.203 | 0.950 | 0.040 | 0.753 | 0.075 |
| σ=0.10 / 30% | 0.087 | 0.212 | 0.949 | 0.040 | 0.564 | 0.103 |

#### HNEI, all inputs clipped to train 1-99th pct — robustness, LSTM, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.961 | 0.044 | 0.961 | 0.044 | 0.961 | 0.044 |
| σ=0.01 / 5% | 0.957 | 0.046 | 0.940 | 0.047 | 0.932 | 0.054 |
| σ=0.02 / 10% | 0.948 | 0.051 | 0.928 | 0.050 | 0.899 | 0.067 |
| σ=0.05 / 20% | 0.877 | 0.073 | 0.901 | 0.054 | 0.781 | 0.102 |
| σ=0.10 / 30% | 0.677 | 0.115 | 0.882 | 0.057 | 0.605 | 0.141 |


### HNEI, only LSTM inputs clipped (trees use raw features)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.140 ± 0.000 | 0.220 | 0.286 ± 0.000 [0.486] | 159.0 ± 0.0 [78.7] |
| RandomForest | 0.036 ± 0.000 | 0.050 | 0.967 ± 0.000 [0.011] | 40.8 ± 0.0 [7.2] |
| LSTM | 0.044 ± 0.001 | 0.055 | 0.960 ± 0.003 [0.019] | 50.3 ± 1.7 [14.4] |
| XGBoost (orig) | 0.037 ± 0.001 | 0.053 | 0.963 ± 0.001 [0.013] | 42.0 ± 0.8 [10.4] |
| XGBoost (matched) | 0.037 ± 0.001 | 0.053 | 0.964 ± 0.001 [0.013] | 41.9 ± 0.6 [10.2] |
| Hybrid (in-sample emb) | 0.032 ± 0.000 | 0.043 | 0.976 ± 0.000 [0.011] | 36.4 ± 0.1 [7.8] |
| Hybrid (OOF stack) | 0.034 ± 0.001 | 0.045 | 0.974 ± 0.001 [0.010] | 38.3 ± 0.8 [7.8] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 14 | -3.84 | 12/14 | 0.0085 |
| Hybrid(OOF stack) vs RandomForest | 14 | -2.31 | 11/14 | 0.0785 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 14 | +1.89 | 3/14 | 0.0353 |
| XGBoost(matched) vs XGBoost(orig) | 14 | -0.17 | 10/14 | 0.0295 |

#### HNEI, only LSTM inputs clipped (trees use raw features) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.975 | 0.033 | 0.975 | 0.033 | 0.975 | 0.033 |
| σ=0.01 / 5% | 0.865 | 0.084 | 0.972 | 0.034 | 0.963 | 0.039 |
| σ=0.02 / 10% | 0.872 | 0.082 | 0.969 | 0.035 | 0.951 | 0.045 |
| σ=0.05 / 20% | 0.855 | 0.086 | 0.965 | 0.036 | 0.913 | 0.059 |
| σ=0.10 / 30% | 0.774 | 0.104 | 0.962 | 0.037 | 0.837 | 0.081 |

#### HNEI, only LSTM inputs clipped (trees use raw features) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.963 | 0.037 | 0.963 | 0.037 | 0.963 | 0.037 |
| σ=0.01 / 5% | -0.431 | 0.275 | 0.963 | 0.037 | 0.929 | 0.047 |
| σ=0.02 / 10% | -0.461 | 0.277 | 0.963 | 0.037 | 0.892 | 0.058 |
| σ=0.05 / 20% | -0.511 | 0.283 | 0.964 | 0.037 | 0.809 | 0.079 |
| σ=0.10 / 30% | -0.546 | 0.287 | 0.963 | 0.037 | 0.706 | 0.102 |

#### HNEI, only LSTM inputs clipped (trees use raw features) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.967 | 0.036 | 0.967 | 0.036 | 0.967 | 0.036 |
| σ=0.01 / 5% | -0.698 | 0.299 | 0.966 | 0.036 | 0.896 | 0.050 |
| σ=0.02 / 10% | -0.789 | 0.307 | 0.965 | 0.036 | 0.825 | 0.063 |
| σ=0.05 / 20% | -0.836 | 0.311 | 0.963 | 0.037 | 0.660 | 0.091 |
| σ=0.10 / 30% | -0.843 | 0.313 | 0.961 | 0.037 | 0.485 | 0.120 |

#### HNEI, only LSTM inputs clipped (trees use raw features) — robustness, LSTM, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.962 | 0.043 | 0.962 | 0.043 | 0.962 | 0.043 |
| σ=0.01 / 5% | 0.961 | 0.044 | 0.954 | 0.045 | 0.938 | 0.053 |
| σ=0.02 / 10% | 0.957 | 0.046 | 0.943 | 0.047 | 0.904 | 0.066 |
| σ=0.05 / 20% | 0.929 | 0.057 | 0.931 | 0.050 | 0.790 | 0.100 |
| σ=0.10 / 30% | 0.835 | 0.083 | 0.921 | 0.052 | 0.610 | 0.140 |


### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.149 ± 0.000 | 0.184 | 0.225 ± 0.001 [0.727] | 24.8 ± 0.0 [13.2] |
| RandomForest | 0.097 ± 0.001 | 0.129 | 0.664 ± 0.006 [0.261] | 16.2 ± 0.1 [12.5] |
| LSTM | 0.123 ± 0.014 | 0.146 | 0.539 ± 0.112 [0.223] | 20.6 ± 2.4 [9.6] |
| XGBoost (orig) | 0.113 ± 0.003 | 0.150 | 0.540 ± 0.013 [0.352] | 18.9 ± 0.4 [12.0] |
| XGBoost (matched) | 0.113 ± 0.003 | 0.150 | 0.539 ± 0.012 [0.352] | 19.0 ± 0.4 [12.4] |
| Hybrid (in-sample emb) | 0.100 ± 0.002 | 0.134 | 0.644 ± 0.015 [0.268] | 16.8 ± 0.4 [12.8] |
| Hybrid (OOF stack) | 0.091 ± 0.004 | 0.115 | 0.715 ± 0.031 [0.299] | 15.2 ± 0.7 [13.3] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 4 | -3.79 | 4/4 | 0.1250 |
| Hybrid(OOF stack) vs RandomForest | 4 | -1.03 | 2/4 | 0.6250 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 4 | -1.60 | 2/4 | 0.6250 |
| XGBoost(matched) vs XGBoost(orig) | 4 | +0.02 | 2/4 | 1.0000 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.687 | 0.093 | 0.687 | 0.093 | 0.687 | 0.093 |
| σ=0.01 / 5% | 0.683 | 0.093 | 0.689 | 0.093 | 0.633 | 0.100 |
| σ=0.02 / 10% | 0.677 | 0.095 | 0.687 | 0.093 | 0.575 | 0.108 |
| σ=0.05 / 20% | 0.645 | 0.101 | 0.691 | 0.092 | 0.455 | 0.124 |
| σ=0.10 / 30% | 0.544 | 0.119 | 0.687 | 0.092 | 0.289 | 0.140 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.548 | 0.112 | 0.548 | 0.112 | 0.548 | 0.112 |
| σ=0.01 / 5% | 0.546 | 0.112 | 0.549 | 0.111 | 0.434 | 0.124 |
| σ=0.02 / 10% | 0.535 | 0.114 | 0.545 | 0.112 | 0.315 | 0.136 |
| σ=0.05 / 20% | 0.500 | 0.119 | 0.545 | 0.112 | 0.039 | 0.166 |
| σ=0.10 / 30% | 0.393 | 0.136 | 0.546 | 0.111 | -0.139 | 0.183 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.668 | 0.096 | 0.668 | 0.096 | 0.668 | 0.096 |
| σ=0.01 / 5% | 0.663 | 0.097 | 0.668 | 0.096 | 0.565 | 0.106 |
| σ=0.02 / 10% | 0.658 | 0.099 | 0.666 | 0.097 | 0.478 | 0.115 |
| σ=0.05 / 20% | 0.612 | 0.107 | 0.668 | 0.097 | 0.244 | 0.137 |
| σ=0.10 / 30% | 0.486 | 0.126 | 0.663 | 0.097 | 0.011 | 0.157 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, LSTM, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.710 | 0.099 | 0.710 | 0.099 | 0.710 | 0.099 |
| σ=0.01 / 5% | 0.709 | 0.099 | 0.709 | 0.099 | 0.678 | 0.104 |
| σ=0.02 / 10% | 0.707 | 0.099 | 0.708 | 0.099 | 0.624 | 0.112 |
| σ=0.05 / 20% | 0.705 | 0.100 | 0.707 | 0.100 | 0.512 | 0.128 |
| σ=0.10 / 30% | 0.667 | 0.107 | 0.703 | 0.100 | 0.369 | 0.143 |


### NASA PCoE, EOL 1.5 Ah (no censoring)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.161 ± 0.004 | 0.189 | -0.156 ± 0.017 [1.701] | 20.1 ± 0.5 [12.0] |
| RandomForest | 0.082 ± 0.004 | 0.132 | 0.607 ± 0.033 [0.300] | 10.3 ± 0.4 [4.8] |
| LSTM | 0.104 ± 0.015 | 0.141 | 0.578 ± 0.127 [0.336] | 13.0 ± 1.9 [5.7] |
| XGBoost (orig) | 0.083 ± 0.001 | 0.134 | 0.591 ± 0.012 [0.374] | 10.3 ± 0.1 [5.9] |
| XGBoost (matched) | 0.083 ± 0.001 | 0.134 | 0.591 ± 0.011 [0.373] | 10.4 ± 0.1 [5.9] |
| Hybrid (in-sample emb) | 0.087 ± 0.003 | 0.135 | 0.586 ± 0.026 [0.364] | 10.9 ± 0.4 [5.3] |
| Hybrid (OOF stack) | 0.078 ± 0.005 | 0.122 | 0.688 ± 0.071 [0.113] | 9.8 ± 0.7 [6.2] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 4 | -0.61 | 3/4 | 0.2500 |
| Hybrid(OOF stack) vs RandomForest | 4 | -0.51 | 2/4 | 0.6250 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 4 | -1.08 | 2/4 | 0.6250 |
| XGBoost(matched) vs XGBoost(orig) | 4 | +0.05 | 1/4 | 0.2500 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.770 | 0.071 | 0.770 | 0.071 | 0.770 | 0.071 |
| σ=0.01 / 5% | 0.770 | 0.071 | 0.771 | 0.071 | 0.692 | 0.082 |
| σ=0.02 / 10% | 0.771 | 0.072 | 0.769 | 0.071 | 0.614 | 0.093 |
| σ=0.05 / 20% | 0.755 | 0.076 | 0.775 | 0.071 | 0.362 | 0.118 |
| σ=0.10 / 30% | 0.650 | 0.088 | 0.759 | 0.072 | 0.152 | 0.136 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.579 | 0.083 | 0.579 | 0.083 | 0.579 | 0.083 |
| σ=0.01 / 5% | 0.573 | 0.084 | 0.582 | 0.082 | 0.556 | 0.086 |
| σ=0.02 / 10% | 0.572 | 0.084 | 0.574 | 0.083 | 0.541 | 0.090 |
| σ=0.05 / 20% | 0.581 | 0.086 | 0.580 | 0.083 | 0.490 | 0.099 |
| σ=0.10 / 30% | 0.506 | 0.099 | 0.574 | 0.083 | 0.371 | 0.111 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.572 | 0.086 | 0.572 | 0.086 | 0.572 | 0.086 |
| σ=0.01 / 5% | 0.574 | 0.085 | 0.571 | 0.085 | 0.542 | 0.090 |
| σ=0.02 / 10% | 0.582 | 0.085 | 0.572 | 0.086 | 0.507 | 0.094 |
| σ=0.05 / 20% | 0.565 | 0.088 | 0.574 | 0.085 | 0.428 | 0.104 |
| σ=0.10 / 30% | 0.491 | 0.101 | 0.558 | 0.087 | 0.297 | 0.117 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, LSTM, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.561 | 0.095 | 0.561 | 0.095 | 0.561 | 0.095 |
| σ=0.01 / 5% | 0.563 | 0.094 | 0.558 | 0.095 | 0.532 | 0.102 |
| σ=0.02 / 10% | 0.557 | 0.095 | 0.557 | 0.095 | 0.469 | 0.111 |
| σ=0.05 / 20% | 0.562 | 0.095 | 0.559 | 0.095 | 0.345 | 0.129 |
| σ=0.10 / 30% | 0.537 | 0.096 | 0.541 | 0.096 | 0.046 | 0.156 |



Total time 2364 s; torch 2.15.0+cpu, xgboost 3.2.0.