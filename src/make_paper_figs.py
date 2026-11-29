"""Figures 2-4 of the HNICEM 2026 camera-ready, drawn at their printed size
(IEEE column = 3.5 in) so the text prints at 6-6.5 pt.

  Fig. 2  fig_rfimp_hnei.png      RF importance on HNEI raw features, mean over the
                                  5 folds, seed 42 (retrains the 200-tree RF only)
  Fig. 3  fig_bench_hnei.png      HNEI MAE (cycles) and R2 per model: mean of 5 seeds,
                                  bars = SD over folds (from summary_v2.json)
  Fig. 4  fig_nasa_curves.png     NASA PCoE (EOL 1.4 Ah) true vs predicted RUL per
                                  held-out cell, seed 42 (from nasa_eol_breakdown.json)

usage: python src/make_paper_figs.py --summary results/v2_1/summary_v2.json \
           --eol results/nasa_eol/nasa_eol_breakdown.json --out figs
"""
import os, sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2 as R  # noqa: E402

SHOW = ["SVM", "RandomForest", "LSTM", "XGBoost (matched)", R.HYB]
LABEL = {"SVM": "SVM", "RandomForest": "RF", "LSTM": "LSTM", "XGBoost (matched)": "XGBoost", R.HYB: "Hybrid"}
plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def rf_importance_hnei(seed=42):
    """Same computation as make_figs_v2.fig_models for config hnei_cliplstm
    (tree inputs raw, min-max scaled on the training cells)."""
    cells, _ = R.load_hnei()
    ids, feats, win = list(cells), R.HNEI_FEATS, 10
    CY = {c: cells[c]["RUL"].values.astype(np.float32) for c in ids}
    imps = []
    for tr_i, _ in GroupKFold(n_splits=5).split(np.zeros(len(ids)), groups=np.array(ids)):
        tr = [ids[i] for i in tr_i]
        raw = {c: cells[c][feats].values.astype(np.float64) for c in ids}
        sc = MinMaxScaler().fit(np.concatenate([raw[c] for c in tr]))
        CX = {c: sc.transform(raw[c]).astype(np.float32) for c in ids}
        _, L, Y, _ = R.build(CX, CY, tr, win)
        imps.append(RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)
                    .fit(L, Y / Y.max()).feature_importances_)
    return feats, np.mean(imps, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--eol", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # Fig. 2: printed at 0.74 column width = 2.6 in
    feats, imp = rf_importance_hnei()
    o = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(2.6, 1.1))
    ax.barh([feats[i] for i in o], imp[o], color="#3b7dd8", height=0.7)
    ax.set_xlabel("Mean RF importance", labelpad=1)
    ax.tick_params(length=2, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.43, right=0.97, top=0.97, bottom=0.27)
    fig.savefig(os.path.join(a.out, "fig_rfimp_hnei.png"), dpi=600); plt.close(fig)

    # Fig. 3: printed at 0.86 column width = 3.0 in
    runs = json.load(open(a.summary))["hnei_cliplstm"]["per_fold"]
    fig, ax = plt.subplots(1, 2, figsize=(3.0, 1.12))
    xs = np.arange(len(SHOW))
    for j, (met, col, title) in enumerate([("MAE_cyc", "#d8743b", "MAE (cycles)"), ("R2", "#3b7dd8", "R$^2$")]):
        per_fold_mean = {m: np.mean([[d[met] for d in r[m]] for r in runs], axis=0) for m in SHOW}
        mu = [per_fold_mean[m].mean() for m in SHOW]
        sd = [per_fold_mean[m].std(ddof=1) for m in SHOW]
        ax[j].bar(xs, mu, yerr=sd, color=col, capsize=1.5, error_kw={"elinewidth": 0.6, "capthick": 0.6})
        ax[j].set_xticks(xs); ax[j].set_xticklabels([LABEL[m] for m in SHOW], rotation=45, ha="right", rotation_mode="anchor", fontsize=5.5)
        ax[j].set_title(title, pad=2)
        ax[j].tick_params(length=2, pad=1.5)
        ax[j].spines[["top", "right"]].set_visible(False)
        if met == "R2":
            ax[j].set_ylim(min(0, min(mu) - 0.1), 1.0)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.88, bottom=0.30, wspace=0.32)
    fig.savefig(os.path.join(a.out, "fig_bench_hnei.png"), dpi=600); plt.close(fig)

    # Fig. 4: printed at 0.92 column width = 3.22 in
    block = json.load(open(a.eol))["eol_1.4"]
    pred, info = block["predictions_seed42"], block["cells_info"]
    fig, axes = plt.subplots(2, 2, figsize=(3.22, 2.0), sharey=True)
    for ax, cell in zip(axes.ravel(), sorted(pred)):
        y = np.array(pred[cell]["y"]); x = np.arange(5, 5 + len(y))   # W = 5
        ax.plot(x, y, color="black", lw=1.1, label="True RUL")
        ax.plot(x, pred[cell][R.HYB], color="#D9661F", lw=0.9, label="Hybrid")
        ax.plot(x, pred[cell]["RandomForest"], color="#7A8FA6", lw=0.7, ls="--", label="Random Forest")
        ax.plot(x, pred[cell]["XGBoost (matched)"], color="#1F3864", lw=0.7, ls=":", label="XGBoost")
        ax.set_title(cell + (" (censored)" if info[cell]["censored"] else ""), pad=2)
        ax.tick_params(length=2, pad=1.5)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Discharge cycle", labelpad=1)
    for ax in axes[:, 0]:
        ax.set_ylabel("RUL (cycles)", labelpad=1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.0, borderaxespad=0.1)
    fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(a.out, "fig_nasa_curves.png"), dpi=600); plt.close(fig)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
