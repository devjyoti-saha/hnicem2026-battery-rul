"""Fixed pipeline (v2) for the RF -> LSTM -> XGBoost battery RUL study.

Same data, features, windows, RF selection and LSTM as the paper notebook, with
the audit fixes applied so each change can be measured:

  1. Proper stacking: XGBoost is trained on the LSTM's out-of-fold (OOF) scalar
     RUL prediction from an inner cell-disjoint split; test rows get the
     full-fold LSTM's prediction. Raw 48-D hidden states from separately trained
     LSTMs share no coordinate system, so OOF *embeddings* would be invalid.
     The original in-sample 48-D embedding hybrid is kept for comparison.
  2. Matched XGBoost budget: the "XGBoost (matched)" baseline uses exactly the
     hybrid's settings, so Hybrid(OOF) - XGBoost(matched) isolates the embedding.
  3. Fold-wise target scale (max training RUL) instead of the global max.
  4. NASA end-of-life variants: 1.4 Ah (paper; B0007 right-censored) and
     1.5 Ah for all four cells (no censoring).
  5. Several seeds; paired Wilcoxon signed-rank test over held-out CELLS, each
     cell's MAE averaged over seeds (seeds reuse the same splits, so pooling
     (seed, fold) would be pseudo-replication). NASA has 4 cells: min p = 0.125.
  6. Robustness on ALL folds, perturbing each cell's series before windowing
     (window and current-cycle vector stay consistent), missing entries filled
     by causal forward-fill (training median at cycle 1); zero-fill kept for
     comparison with the paper. Hybrid, matched XGBoost and RF are all perturbed.
  7. HNEI clipping to the training cells' 1st-99th percentile before scaling
     (raw duration spikes up to 9.6e5 s): "hnei_clip" clips every input;
     "hnei_cliplstm" clips only the LSTM's sequence inputs, so the tree models
     (and the hybrid's XGBoost stage) keep their raw features. Clipping ties
     tail values, so it is not neutral for trees.
  8. Robustness also covers the standalone LSTM and averages 3 random draws per
     level; SDs use ddof=1.
Known minor issue: the inner OOF split reuses the outer fold's scaler, RF
feature subset and target scale (fit on all outer training cells).

Errors are reported in cycles and, for comparison with the paper tables,
divided by the dataset's global max RUL (a reporting constant only; training
never sees it).

Run from the project folder:  python src/run_v2.py --seeds 42,7,123 --out results_v2
"""
import os, glob, json, time, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import wilcoxon
import xgboost as xgb
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = torch.device("cpu")
torch.set_num_threads(max(1, os.cpu_count() or 1))

LSTM_HIDDEN, LSTM_EPOCHS, LSTM_LR = 48, 40, 1e-3
HYB_PARAMS = dict(n_estimators=600, max_depth=5, learning_rate=0.04, subsample=0.9,
                  colsample_bytree=0.8, reg_lambda=1.0)
XGB_ORIG_PARAMS = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                       colsample_bytree=0.9)

HNEI_FEATS = ["Discharge Time (s)", "Decrement 3.6-3.4V (s)", "Max. Voltage Dischar. (V)",
              "Min. Voltage Charg. (V)", "Time at 4.15V (s)", "Time constant current (s)",
              "Charging time (s)", "Total time (s)"]
NASA_FEATS = ["capacity", "discharge_time", "mean_voltage", "min_voltage", "max_voltage",
              "mean_current", "mean_temp", "max_temp", "time_below_3p2V"]

MODELS = ["SVM", "RandomForest", "LSTM", "XGBoost (orig)", "XGBoost (matched)",
          "Hybrid (in-sample emb)", "Hybrid (OOF stack)"]
HYB = "Hybrid (OOF stack)"


# ----------------------------------------------------------------- data
def load_hnei():
    cells = {}
    for fp in sorted(glob.glob(os.path.join(ROOT, "data", "HNEI", "HNEI_*_features.csv"))):
        cid = os.path.basename(fp).split("_")[1]
        df = pd.read_csv(fp, index_col=0).sort_values("Cycle_Index").reset_index(drop=True)
        cells[cid] = df
    return cells, {}


def load_nasa(eol_ah):
    cells, info = {}, {}
    for fp in sorted(glob.glob(os.path.join(ROOT, "data", "NASA", "nasa_B*.csv"))):
        cid = os.path.basename(fp).replace("nasa_", "").replace(".csv", "")
        df = pd.read_csv(fp).sort_values("Cycle_Index").reset_index(drop=True)
        cap = df["capacity"].values
        below = np.where(cap <= eol_ah)[0]
        eol = int(below[0]) if len(below) else len(cap) - 1
        df["RUL"] = np.clip(eol - np.arange(len(cap)), 0, None).astype(float)
        cells[cid] = df
        info[cid] = {"eol_index": eol, "censored": bool(len(below) == 0),
                     "rul_max": int(df["RUL"].max())}
    return cells, info


def windows(X, y, win):
    n = len(X) - win + 1
    if n <= 0:
        return None
    S = np.stack([X[i:i + win] for i in range(n)]).astype(np.float32)
    return S, S[:, -1, :].copy(), y[win - 1:].astype(np.float32)


def build(cells_X, cells_y, cl, win):
    S, L, Y, idx = [], [], [], {}
    pos = 0
    for c in cl:
        o = windows(cells_X[c], cells_y[c], win)
        if o is None:
            continue
        S.append(o[0]); L.append(o[1]); Y.append(o[2])
        idx[c] = (pos, pos + len(o[2])); pos += len(o[2])
    return np.concatenate(S), np.concatenate(L), np.concatenate(Y), idx


# ----------------------------------------------------------------- models
class LSTMEncoder(nn.Module):
    def __init__(self, n_feat, hidden=LSTM_HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))

    def forward(self, x, return_embed=False):
        _, (h, _) = self.lstm(x)
        emb = h[-1]
        pred = self.head(emb).squeeze(-1)
        return (pred, emb) if return_embed else pred


def train_lstm(Xtr, ytr):
    model = LSTMEncoder(Xtr.shape[2]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    lossf = nn.MSELoss()
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr)
    n, bs = len(Xt), 256
    model.train()
    for _ in range(LSTM_EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b]); loss.backward(); opt.step()
    return model


@torch.no_grad()
def embed(model, X):
    model.eval()
    pred, emb = model(torch.tensor(X), return_embed=True)
    return pred.numpy(), emb.numpy()


def metrics(y_cyc, p_cyc, report_scale):
    mae = mean_absolute_error(y_cyc, p_cyc)
    rmse = float(np.sqrt(mean_squared_error(y_cyc, p_cyc)))
    return {"MAE_cyc": float(mae), "RMSE_cyc": rmse, "R2": float(r2_score(y_cyc, p_cyc)),
            "MAE": float(mae / report_scale), "RMSE": rmse / report_scale}


# ----------------------------------------------------------------- perturbation
def perturb_noise(X, sigma, rng):
    return (X + rng.normal(0, sigma, X.shape)).astype(np.float32)


def apply_mask(X, M, fill_values, mode):
    """Missing entries M filled by causal forward fill (training median at the
    first cycle) or by zeros (sensor stuck at its floor)."""
    if mode == "zero":
        Xm = X.copy(); Xm[M] = 0.0
        return Xm.astype(np.float32)
    df = pd.DataFrame(X.copy()); df = df.mask(M)
    df = df.ffill()
    for j in range(df.shape[1]):
        df[j] = df[j].fillna(fill_values[j])
    return df.values.astype(np.float32)


# ----------------------------------------------------------------- one run
ROBUST_MODELS = [HYB, "XGBoost (matched)", "RandomForest", "LSTM"]
N_DRAWS = 3   # perturbation draws per level, averaged


def run(cells, feats, win, n_splits, seed, report_scale, do_robust, clip=False, pred_sink=None):
    """clip: False (no clipping), "all" (tree and LSTM inputs clipped), or
    "lstm" (only the LSTM's sequence inputs clipped; trees keep raw features).
    pred_sink: optional dict filled with each held-out cell's true RUL ("y", in
    cycles, one value per window = cycles W..end) and every model's prediction."""
    np.random.seed(seed); torch.manual_seed(seed)
    ids = list(cells.keys())
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(ids)), groups=np.array(ids)))
    per_fold = {m: [] for m in MODELS}
    per_cell = {m: {} for m in MODELS}
    kept = []
    robust = {r: {"noise": {}, "missing_ffill": {}, "missing_zero": {}} for r in ROBUST_MODELS}
    rng = np.random.default_rng(seed)

    for fi, (tr_i, te_i) in enumerate(folds):
        tr = [ids[i] for i in tr_i]; te = [ids[i] for i in te_i]
        raw = {c: cells[c][feats].values.astype(np.float64) for c in ids}
        clipped = raw
        if clip:  # clip raw sensor spikes to the training cells' 1st-99th percentile
            pool = np.concatenate([raw[c] for c in tr])
            lo, hi = np.percentile(pool, 1, axis=0), np.percentile(pool, 99, axis=0)
            clipped = {c: np.clip(v, lo, hi) for c, v in raw.items()}
        tree_raw = clipped if clip == "all" else raw
        seq_raw = clipped
        sc_t = MinMaxScaler().fit(np.concatenate([tree_raw[c] for c in tr]))
        sc_s = MinMaxScaler().fit(np.concatenate([seq_raw[c] for c in tr]))
        CXt = {c: sc_t.transform(tree_raw[c]).astype(np.float32) for c in ids}   # tree inputs
        CXs = {c: sc_s.transform(seq_raw[c]).astype(np.float32) for c in ids}    # LSTM inputs
        CY = {c: cells[c]["RUL"].values.astype(np.float32) for c in ids}
        Str, _, Ytr, tr_idx = build(CXs, CY, tr, win)
        _, Ltr, _, _ = build(CXt, CY, tr, win)
        Ste, _, Yte, te_idx = build(CXs, CY, te, win)
        _, Lte, _, _ = build(CXt, CY, te, win)
        scale = float(Ytr.max())                     # fold-wise target scale
        ytr = Ytr / scale

        rf_fs = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1).fit(Ltr, ytr)
        imp = rf_fs.feature_importances_
        keep = np.where(imp >= imp.mean() * 0.5)[0]
        if len(keep) < 2:
            keep = np.argsort(imp)[-4:]
        kept.append([feats[k] for k in keep])
        Ltr_s, Lte_s, Str_s, Ste_s = Ltr[:, keep], Lte[:, keep], Str[:, :, keep], Ste[:, :, keep]

        def score(p, m):
            for c, (a, b) in te_idx.items():
                per_cell[m].setdefault(c, []).append(float(mean_absolute_error(Yte[a:b], p[a:b] * scale)))
                if pred_sink is not None:
                    pred_sink.setdefault(c, {"y": Yte[a:b].tolist()})[m] = (p[a:b] * scale).tolist()
            per_fold[m].append(metrics(Yte, p * scale, report_scale))

        score(SVR(C=10, gamma="scale").fit(Ltr_s, ytr).predict(Lte_s), "SVM")
        rf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1).fit(Ltr_s, ytr)
        score(rf.predict(Lte_s), "RandomForest")
        x_o = xgb.XGBRegressor(**XGB_ORIG_PARAMS, random_state=seed, n_jobs=-1).fit(Ltr_s, ytr)
        score(x_o.predict(Lte_s), "XGBoost (orig)")
        x_m = xgb.XGBRegressor(**HYB_PARAMS, random_state=seed, n_jobs=-1).fit(Ltr_s, ytr)
        score(x_m.predict(Lte_s), "XGBoost (matched)")

        lstm = train_lstm(Str_s, ytr)
        lp_te, emb_te = embed(lstm, Ste_s)
        _, emb_tr_in = embed(lstm, Str_s)
        score(lp_te, "LSTM")

        # original hybrid: 48-D embedding, training embeddings in-sample
        h_in = xgb.XGBRegressor(**HYB_PARAMS, random_state=seed, n_jobs=-1).fit(
            np.concatenate([Ltr_s, emb_tr_in], 1), ytr)
        score(h_in.predict(np.concatenate([Lte_s, emb_te], 1)), "Hybrid (in-sample emb)")

        # stacked hybrid: out-of-fold scalar LSTM prediction (shared coordinate system)
        oof_pred = np.zeros(len(ytr), np.float32)
        tr_cells_w = [c for c in tr if c in tr_idx]
        n_inner = min(3, len(tr_cells_w))
        for itr_i, iva_i in GroupKFold(n_splits=n_inner).split(
                np.zeros(len(tr_cells_w)), groups=np.array(tr_cells_w)):
            itr = [tr_cells_w[i] for i in itr_i]; iva = [tr_cells_w[i] for i in iva_i]
            rows_tr = np.concatenate([np.arange(*tr_idx[c]) for c in itr])
            rows_va = np.concatenate([np.arange(*tr_idx[c]) for c in iva])
            m_in = train_lstm(Str_s[rows_tr], ytr[rows_tr])
            pv, _ = embed(m_in, Str_s[rows_va])
            oof_pred[rows_va] = pv
        h_oof = xgb.XGBRegressor(**HYB_PARAMS, random_state=seed, n_jobs=-1).fit(
            np.concatenate([Ltr_s, oof_pred[:, None]], 1), ytr)
        score(h_oof.predict(np.concatenate([Lte_s, lp_te[:, None]], 1)), HYB)

        if do_robust:
            med_t = np.median(np.concatenate([CXt[c] for c in tr]), axis=0)
            med_s = np.median(np.concatenate([CXs[c] for c in tr]), axis=0)

            def eval_pert(kind, lvl):
                acc = {m: [] for m in ROBUST_MODELS}
                for _ in range(N_DRAWS):
                    PXt, PXs = {}, {}
                    for c in te:   # one random draw per cell, applied to both input views
                        if kind == "noise":
                            N = rng.normal(0, lvl, CXt[c].shape)
                            PXt[c] = (CXt[c] + N).astype(np.float32); PXs[c] = (CXs[c] + N).astype(np.float32)
                        else:
                            M = rng.random(CXt[c].shape) < lvl
                            mode = "zero" if kind == "missing_zero" else "ffill"
                            PXt[c] = apply_mask(CXt[c], M, med_t, mode); PXs[c] = apply_mask(CXs[c], M, med_s, mode)
                    S, _, Y, _ = build(PXs, CY, te, win)
                    _, L, _, _ = build(PXt, CY, te, win)
                    Ls = L[:, keep]
                    lp, _ = embed(lstm, S[:, :, keep])
                    preds = {HYB: h_oof.predict(np.concatenate([Ls, lp[:, None]], 1)),
                             "XGBoost (matched)": x_m.predict(Ls), "RandomForest": rf.predict(Ls),
                             "LSTM": lp}
                    for m, p in preds.items():
                        acc[m].append(metrics(Y, p * scale, report_scale))
                for m in ROBUST_MODELS:
                    robust[m][kind].setdefault(lvl, []).append(
                        {k: float(np.mean([a[k] for a in acc[m]])) for k in acc[m][0]})

            for s in [0.0, 0.01, 0.02, 0.05, 0.10]:
                eval_pert("noise", s)
            for f in [0.0, 0.05, 0.10, 0.20, 0.30]:
                eval_pert("missing_ffill", f)
                eval_pert("missing_zero", f)
        print(f"    seed {seed} fold {fi}: test={te} kept={len(keep)} "
              f"hybSTACK MAE={per_fold[HYB][-1]['MAE_cyc']:.1f} "
              f"hybIN={per_fold['Hybrid (in-sample emb)'][-1]['MAE_cyc']:.1f} "
              f"xgbM={per_fold['XGBoost (matched)'][-1]['MAE_cyc']:.1f} "
              f"RF={per_fold['RandomForest'][-1]['MAE_cyc']:.1f}", flush=True)
    return per_fold, robust, kept, per_cell


def mean_sd(vals):
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def summarize(all_runs):
    """all_runs: list of per_fold dicts (one per seed). Mean over folds per seed,
    then mean +- SD over seeds; also the pooled fold SD for seed 42."""
    out = {}
    for m in MODELS:
        out[m] = {}
        for k in ["MAE", "RMSE", "R2", "MAE_cyc"]:
            seed_means = [np.mean([d[k] for d in r[m]]) for r in all_runs]
            out[m][k] = mean_sd(seed_means)
            out[m][k + "_foldsd_seed0"] = float(np.std([d[k] for d in all_runs[0][m]], ddof=1))
    return out


def paired(cell_runs, a, b):
    """One value per held-out cell: its MAE (cycles) averaged over seeds."""
    cells = sorted(cell_runs[0][a])
    xa = np.array([np.mean([r[a][c][0] for r in cell_runs]) for c in cells])
    xb = np.array([np.mean([r[b][c][0] for r in cell_runs]) for c in cells])
    diff = xa - xb
    try:
        p = float(wilcoxon(xa, xb).pvalue)
    except ValueError:
        p = float("nan")
    return {"n_pairs": int(len(diff)), "mean_diff_cyc": float(diff.mean()),
            "a_better_count": int((diff < 0).sum()), "wilcoxon_p": p}


def md_table(title, summ, nseeds):
    lines = [f"### {title}", "",
             f"Mean over folds, then mean ± SD over {nseeds} seed(s). Fold SD (first seed) in brackets.", "",
             "| Model | MAE | RMSE | R² | MAE (cycles) |", "|---|---|---|---|---|"]
    for m in MODELS:
        s = summ[m]
        lines.append(f"| {m} | {s['MAE'][0]:.3f} ± {s['MAE'][1]:.3f} | {s['RMSE'][0]:.3f} | "
                     f"{s['R2'][0]:.3f} ± {s['R2'][1]:.3f} [{s['R2_foldsd_seed0']:.3f}] | "
                     f"{s['MAE_cyc'][0]:.1f} ± {s['MAE_cyc'][1]:.1f} [{s['MAE_cyc_foldsd_seed0']:.1f}] |")
    return "\n".join(lines) + "\n"


def md_robust(title, robust_all):
    lines = []
    for m, r in robust_all.items():
        lines += md_robust_one(f"{title} — robustness, {m}", r)
    return "\n".join(lines) + "\n"


def md_robust_one(title, robust):
    lines = [f"#### {title}, mean over all folds (first seed)", "",
             "| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |",
             "|---|---|---|---|---|---|---|"]
    ns = sorted(robust["noise"]); ms = sorted(robust["missing_ffill"])
    for s, f in zip(ns, ms):
        def g(kind, key, lvl):
            return np.mean([d[key] for d in robust[kind][lvl]])
        lines.append(f"| σ={s:.2f} / {int(f*100)}% | {g('noise','R2',s):.3f} | {g('noise','MAE',s):.3f} | "
                     f"{g('missing_ffill','R2',f):.3f} | {g('missing_ffill','MAE',f):.3f} | "
                     f"{g('missing_zero','R2',f):.3f} | {g('missing_zero','MAE',f):.3f} |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,7,123,2024,31")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--datasets", default="hnei,hnei_clip,hnei_cliplstm,nasa_eol14,nasa_eol15")
    args = ap.parse_args()
    global LSTM_EPOCHS
    LSTM_EPOCHS = args.epochs
    seeds = [int(s) for s in args.seeds.split(",")]
    out = os.path.join(ROOT, args.out); os.makedirs(out, exist_ok=True)

    configs = {
        "hnei": ("HNEI (14 cells, 5-fold)", lambda: load_hnei(), HNEI_FEATS, 10, 5),
        "hnei_clip": ("HNEI, all inputs clipped to train 1-99th pct", lambda: load_hnei(), HNEI_FEATS, 10, 5),
        "hnei_cliplstm": ("HNEI, only LSTM inputs clipped (trees use raw features)", lambda: load_hnei(), HNEI_FEATS, 10, 5),
        "nasa_eol14": ("NASA PCoE, EOL 1.4 Ah (paper; B0007 censored)", lambda: load_nasa(1.4), NASA_FEATS, 5, 4),
        "nasa_eol15": ("NASA PCoE, EOL 1.5 Ah (no censoring)", lambda: load_nasa(1.5), NASA_FEATS, 5, 4),
    }
    report = ["# v2 results (fixed pipeline)", "",
              "Changes vs paper: OOF stacking of the LSTM prediction, matched XGBoost budget, fold-wise target scale, "
              "multi-seed, coupled all-fold robustness. Normalized errors = cycles / global max RUL "
              "(reporting only).", ""]
    full = {}
    t0 = time.time()
    for key in args.datasets.split(","):
        label, loader, feats, win, k = configs[key]
        cells, info = loader()
        gmax = float(max(df["RUL"].max() for df in cells.values()))
        print(f"\n##### {label} | cells={list(cells)} | global max RUL={gmax:.0f} | {info}", flush=True)
        runs, cell_runs, robust0, kept0 = [], [], None, None
        for i, s in enumerate(seeds):
            pf, rob, kept, pc = run(cells, feats, win, k, s, gmax, do_robust=(i == 0),
                                    clip={"hnei_clip": "all", "hnei_cliplstm": "lstm"}.get(key, False))
            runs.append(pf); cell_runs.append(pc)
            if i == 0:
                robust0, kept0 = rob, kept
        summ = summarize(runs)
        tests = {
            "Hybrid(OOF stack) vs XGBoost(matched)": paired(cell_runs, HYB, "XGBoost (matched)"),
            "Hybrid(OOF stack) vs RandomForest": paired(cell_runs, HYB, "RandomForest"),
            "Hybrid(OOF stack) vs Hybrid(in-sample)": paired(cell_runs, HYB, "Hybrid (in-sample emb)"),
            "XGBoost(matched) vs XGBoost(orig)": paired(cell_runs, "XGBoost (matched)", "XGBoost (orig)"),
        }
        full[key] = {"label": label, "cells_info": info, "global_max_rul": gmax, "seeds": seeds,
                     "summary": summ, "paired_tests_MAE_cycles": tests, "kept_features_seed0": kept0,
                     "per_fold": runs, "per_cell_MAE_cyc": cell_runs,
                     "robustness_seed0": {m: {kind: {str(l): v for l, v in d.items()} for kind, d in r.items()}
                                          for m, r in robust0.items()}}
        report.append(md_table(label, summ, len(seeds)))
        report.append("Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:\n")
        report.append("| Comparison | pairs | mean diff (cyc) | first better | p |\n|---|---|---|---|---|")
        for n, t in tests.items():
            report.append(f"| {n} | {t['n_pairs']} | {t['mean_diff_cyc']:+.2f} | "
                          f"{t['a_better_count']}/{t['n_pairs']} | {t['wilcoxon_p']:.4f} |")
        report.append("")
        report.append(md_robust(label, robust0))
        print("\n".join(report[-12:]), flush=True)

    report.append(f"\nTotal time {time.time() - t0:.0f} s; torch {torch.__version__}, xgboost {xgb.__version__}.")
    json.dump(full, open(os.path.join(out, "summary_v2.json"), "w"), indent=1)
    open(os.path.join(out, "tables.md"), "w", encoding="utf-8").write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
