## NASA PCoE, EOL 1.4 Ah

Test records (W=5 windows, 4 cells): 620; post-EOL (RUL = 0): 141 (22.7%). Mean over 4 held-out cells, then over 5 seeds.

| Model | MAE all | R2 all | MAE pre-EOL | RMSE pre-EOL | R2 pre-EOL | MAE RUL = 0 | MAE 1-40 | MAE 41-80 | MAE > 80 |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid | 15.2 | 0.715 | 17.6 | 21.1 | 0.601 | 1.7 | 8.5 | 18.0 | 33.1 |
| Random Forest | 16.2 | 0.664 | 19.5 | 24.1 | 0.492 | 0.6 | 7.5 | 18.9 | 38.3 |
| XGBoost | 19.0 | 0.539 | 22.6 | 28.1 | 0.248 | 3.3 | 9.4 | 21.9 | 41.9 |
| LSTM | 20.6 | 0.539 | 21.6 | 25.3 | 0.366 | 13.9 | 12.7 | 21.0 | 35.1 |
| SVM | 24.8 | 0.225 | 24.6 | 31.8 | -0.071 | 24.3 | 8.3 | 19.7 | 51.3 |

Per-cell MAE before EOL (cycles):

| Model | B0005 | B0006 | B0007 | B0018 |
|---|---|---|---|---|
| Hybrid | 8.9 | 17.9 | 35.9 | 7.7 |
| Random Forest | 15.7 | 20.2 | 34.7 | 7.4 |
| XGBoost | 17.0 | 27.8 | 36.0 | 9.5 |
| LSTM | 14.0 | 28.5 | 32.4 | 11.4 |
| SVM | 24.7 | 32.0 | 35.5 | 6.0 |

Figure: results/nasa_eol/nasa_curves_eol14.png

## NASA PCoE, EOL 1.5 Ah

Test records (W=5 windows, 4 cells): 620; post-EOL (RUL = 0): 269 (43.4%). Mean over 4 held-out cells, then over 5 seeds.

| Model | MAE all | R2 all | MAE pre-EOL | RMSE pre-EOL | R2 pre-EOL | MAE RUL = 0 | MAE 1-40 | MAE 41-80 | MAE > 80 |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid | 9.8 | 0.688 | 15.9 | 20.0 | 0.277 | 1.0 | 8.5 | 18.0 | 39.5 |
| Random Forest | 10.3 | 0.607 | 17.5 | 21.9 | 0.055 | 0.5 | 9.7 | 20.4 | 38.3 |
| XGBoost | 10.4 | 0.591 | 17.3 | 22.2 | 0.012 | 1.0 | 8.4 | 21.0 | 39.7 |
| LSTM | 13.0 | 0.578 | 18.9 | 22.4 | 0.087 | 4.9 | 10.8 | 22.2 | 41.4 |
| SVM | 20.1 | -0.156 | 21.5 | 26.6 | -0.902 | 20.0 | 12.3 | 27.3 | 33.7 |

Per-cell MAE before EOL (cycles):

| Model | B0005 | B0006 | B0007 | B0018 |
|---|---|---|---|---|
| Hybrid | 10.7 | 18.8 | 25.5 | 8.4 |
| Random Forest | 11.3 | 23.6 | 25.0 | 10.2 |
| XGBoost | 10.4 | 24.4 | 25.8 | 8.5 |
| LSTM | 21.8 | 23.3 | 23.6 | 6.8 |
| SVM | 15.0 | 39.9 | 22.7 | 8.4 |

Figure: results/nasa_eol/nasa_curves_eol15.png
