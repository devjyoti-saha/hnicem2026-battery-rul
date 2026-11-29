"""Figures for the v2 paper, read from the cloud run's summary_v2.json.

python src/make_figs_v2.py --summary results/v2_1/summary_v2.json --out results_v2/figures \
       --keys hnei_cliplstm,nasa_eol14
Per dataset key:
  fig_v2_benchmark_<k>.png  MAE (cycles) and R2 per model: mean over 5 seeds,
                            error bars = SD over folds of the seed-averaged fold values
  fig_v2_noise_<k>.png      R2 vs Gaussian noise (seed 42, all folds, 3 draws) incl. LSTM
  fig_v2_rfimp_<k>.png      RF importance averaged over folds (seed 42; retrains RF only)
  fig_v2_traj_<k>.png       true vs predicted RUL, first held-out cell of fold 1 (seed 42;
                            retrains that fold's models)
"""
import os, sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2 as R
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
import xgboost as xgb
import torch

SHOW = ["SVM", "RandomForest", "LSTM", "XGBoost (matched)", R.HYB]
LABEL = {"SVM": "SVM", "RandomForest": "RF", "LSTM": "LSTM", "XGBoost (matched)": "XGBoost", R.HYB: "Hybrid"}
CFG = {"hnei": ("HNEI", R.load_hnei, R.HNEI_FEATS, 10, 5, False),
       "hnei_clip": ("HNEI", R.load_hnei, R.HNEI_FEATS, 10, 5, "all"),
       "hnei_cliplstm": ("HNEI", R.load_hnei, R.HNEI_FEATS, 10, 5, "lstm"),
       "nasa_eol14": ("NASA PCoE", lambda: R.load_nasa(1.4), R.NASA_FEATS, 5, 4, False),
       "nasa_eol15": ("NASA PCoE", lambda: R.load_nasa(1.5), R.NASA_FEATS, 5, 4, False)}


def views(cells, feats, tr, ids, clip):
    raw = {c: cells[c][feats].values.astype(np.float64) for c in ids}
    clipped = raw
    if clip:
        pool = np.concatenate([raw[c] for c in tr])
        lo, hi = np.percentile(pool, 1, axis=0), np.percentile(pool, 99, axis=0)
        clipped = {c: np.clip(v, lo, hi) for c, v in raw.items()}
    tree_raw = clipped if clip == "all" else raw
    st = MinMaxScaler().fit(np.concatenate([tree_raw[c] for c in tr]))
    ss = MinMaxScaler().fit(np.concatenate([clipped[c] for c in tr]))
    return ({c: st.transform(tree_raw[c]).astype(np.float32) for c in ids},
            {c: ss.transform(clipped[c]).astype(np.float32) for c in ids})


def fig_models(cells, feats, win, k, clip, seed=42):
    np.random.seed(seed); torch.manual_seed(seed)
    ids = list(cells)
    folds = list(GroupKFold(n_splits=k).split(np.zeros(len(ids)), groups=np.array(ids)))
    CY = {c: cells[c]["RUL"].values.astype(np.float32) for c in ids}
    imps, traj = [], None
    for fi, (tr_i, te_i) in enumerate(folds):
        tr = [ids[i] for i in tr_i]; te = [ids[i] for i in te_i]
        CXt, CXs = views(cells, feats, tr, ids, clip)
        Str, _, Ytr, tr_idx = R.build(CXs, CY, tr, win)
        _, Ltr, _, _ = R.build(CXt, CY, tr, win)
        scale = float(Ytr.max()); ytr = Ytr / scale
        imp = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1).fit(Ltr, ytr).feature_importances_
        imps.append(imp)
        if fi > 0:
            continue
        keep = np.where(imp >= imp.mean() * 0.5)[0]
        if len(keep) < 2:
            keep = np.argsort(imp)[-4:]
        Ltr_s, Str_s = Ltr[:, keep], Str[:, :, keep]
        xm = xgb.XGBRegressor(**R.HYB_PARAMS, random_state=seed, n_jobs=-1).fit(Ltr_s, ytr)
        lstm = R.train_lstm(Str_s, ytr)
        oof = np.zeros(len(ytr), np.float32)
        trw = [c for c in tr if c in tr_idx]
        for a, b in GroupKFold(n_splits=min(3, len(trw))).split(np.zeros(len(trw)), groups=np.array(trw)):
            rtr = np.concatenate([np.arange(*tr_idx[trw[i]]) for i in a])
            rva = np.concatenate([np.arange(*tr_idx[trw[i]]) for i in b])
            oof[rva] = R.embed(R.train_lstm(Str_s[rtr], ytr[rtr]), Str_s[rva])[0]
        h = xgb.XGBRegressor(**R.HYB_PARAMS, random_state=seed, n_jobs=-1).fit(
            np.concatenate([Ltr_s, oof[:, None]], 1), ytr)
        S, _, Y, _ = R.build(CXs, CY, [te[0]], win)
        _, L, _, _ = R.build(CXt, CY, [te[0]], win)
        lp = R.embed(lstm, S[:, :, keep])[0]
        traj = (te[0], Y, h.predict(np.concatenate([L[:, keep], lp[:, None]], 1)) * scale,
                xm.predict(L[:, keep]) * scale)
    return np.mean(imps, 0), traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v2/figures")
    ap.add_argument("--summary", default="results/v2_1/summary_v2.json")
    ap.add_argument("--keys", default="hnei_cliplstm,hnei_clip,nasa_eol14")
    a = ap.parse_args()
    out = os.path.join(R.ROOT, a.out); os.makedirs(out, exist_ok=True)
    summ = json.load(open(os.path.join(R.ROOT, a.summary)))
    plt.rcParams.update({"font.size": 9})
    for key in a.keys.split(","):
        lab, loader, feats, win, k, clip = CFG[key]
        runs = summ[key]["per_fold"]                     # list over seeds
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); xs = np.arange(len(SHOW))
        for j, (met, col) in enumerate([("MAE_cyc", "#d8743b"), ("R2", "#3b7dd8")]):
            per_fold_mean = {m: np.mean([[d[met] for d in r[m]] for r in runs], axis=0) for m in SHOW}
            mu = [per_fold_mean[m].mean() for m in SHOW]
            sd = [per_fold_mean[m].std(ddof=1) for m in SHOW]
            ax[j].bar(xs, mu, yerr=sd, color=col, capsize=3)
            ax[j].set_xticks(xs); ax[j].set_xticklabels([LABEL[m] for m in SHOW], rotation=20)
            ax[j].set_title(f"{'MAE (cycles)' if met == 'MAE_cyc' else 'R$^2$'} — {lab}")
            if met == "R2":
                ax[j].set_ylim(min(0, min(mu) - 0.1), 1.0)
        plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_v2_benchmark_{key}.png"), dpi=220); plt.close()

        rob = summ[key]["robustness_seed0"]
        plt.figure(figsize=(5.2, 2.8))
        for m, col in [(R.HYB, "#d8743b"), ("LSTM", "#9b59b6"), ("XGBoost (matched)", "#3b7dd8"),
                       ("RandomForest", "#3bd87d")]:
            ss = sorted(rob[m]["noise"], key=float)
            plt.plot([float(s) for s in ss], [np.mean([d["R2"] for d in rob[m]["noise"][s]]) for s in ss],
                     "o-", color=col, label=LABEL[m])
        plt.xlabel("Gaussian noise $\\sigma$ (scaled units)"); plt.ylabel("R$^2$ (mean over folds)")
        plt.title(f"Noise robustness ({lab})"); plt.legend(fontsize=8); plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_v2_noise_{key}.png"), dpi=220); plt.close()

        cells, _ = loader()
        imp, traj = fig_models(cells, feats, win, k, clip)
        o = np.argsort(imp)
        plt.figure(figsize=(5.2, 2.8))
        plt.barh([feats[i] for i in o], imp[o], color="#3b7dd8")
        plt.xlabel("Mean RF importance"); plt.title(f"RF feature importance ({lab})")
        plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_v2_rfimp_{key}.png"), dpi=220); plt.close()

        c0, Y, ph, px = traj
        plt.figure(figsize=(5.2, 2.9))
        plt.plot(Y, "k", label="True RUL")
        plt.plot(ph, color="#d8743b", alpha=0.85, label="Hybrid")
        plt.plot(px, color="#3b7dd8", alpha=0.6, lw=0.8, label="XGBoost")
        plt.xlabel("Window index"); plt.ylabel("RUL (cycles)")
        plt.title(f"Held-out cell {c0} ({lab})"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_v2_traj_{key}.png"), dpi=220); plt.close()
        print("figures done:", key, flush=True)


if __name__ == "__main__":
    main()
