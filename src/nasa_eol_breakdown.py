"""NASA PCoE error breakdown requested in the HNICEM 2026 review (paper 1458).

Re-runs the NASA leave-one-cell-out experiment of run_v2.py (same seeds, folds,
features and models; robustness off) and keeps every held-out prediction, then
reports for each end-of-life threshold:
  * all records vs. records before end-of-life only (true RUL > 0);
  * MAE by remaining-life range (RUL = 0, 1-40, 41-80, > 80 cycles);
  * per-cell MAE before end-of-life;
  * per-cell prediction curves (seed 42) -> <out>/nasa_curves_eol{14,15}.png.

Run from the project folder:  python src/nasa_eol_breakdown.py --out results_eol
"""
import os, sys, json, argparse
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2 as R  # noqa: E402

SHOW = [R.HYB, "RandomForest", "XGBoost (matched)", "LSTM", "SVM"]
NAMES = {R.HYB: "Hybrid", "RandomForest": "Random Forest", "XGBoost (matched)": "XGBoost",
         "LSTM": "LSTM", "SVM": "SVM"}
BINS = [("RUL = 0", 0, 0), ("1-40", 1, 40), ("41-80", 41, 80), ("> 80", 81, 10 ** 6)]


def m3(y, p):
    if len(y) == 0:
        return None
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p)) if len(y) > 1 and np.var(y) > 0 else float("nan"), "n": int(len(y))}


def mean_of(dicts, k):
    v = [d[k] for d in dicts if d is not None and not np.isnan(d[k])]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,7,123,2024,31")
    ap.add_argument("--out", default="results_eol")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = os.path.join(R.ROOT, args.out); os.makedirs(out, exist_ok=True)
    figdir = out
    report, full = [], {}

    for eol in (1.4, 1.5):
        cells, info = R.load_nasa(eol)
        gmax = float(max(df["RUL"].max() for df in cells.values()))
        sinks = []
        for s in seeds:
            sink = {}
            R.run(cells, R.NASA_FEATS, 5, 4, s, gmax, do_robust=False, pred_sink=sink)
            sinks.append(sink)
        cell_ids = sorted(sinks[0])

        # per seed: mean over held-out cells (= folds for NASA) of per-cell metrics
        res = {}
        for m in SHOW:
            allr, pre = [], []
            per_cell_pre = {c: [] for c in cell_ids}
            bins = {b[0]: [] for b in BINS}
            for sink in sinks:
                a_list, p_list = [], []
                for c in cell_ids:
                    y = np.array(sink[c]["y"]); p = np.array(sink[c][m])
                    a_list.append(m3(y, p))
                    k = y > 0
                    pm = m3(y[k], p[k]); p_list.append(pm)
                    per_cell_pre[c].append(pm["MAE"])
                    for name, lo, hi in BINS:
                        kb = (y >= lo) & (y <= hi)
                        if kb.any():
                            bins[name].append(np.abs(y[kb] - p[kb]))
                allr.append({k2: mean_of(a_list, k2) for k2 in ("MAE", "RMSE", "R2")})
                pre.append({k2: mean_of(p_list, k2) for k2 in ("MAE", "RMSE", "R2")})
            res[m] = {
                "all": {k2: float(np.mean([d[k2] for d in allr])) for k2 in ("MAE", "RMSE", "R2")},
                "pre_eol": {k2: float(np.mean([d[k2] for d in pre])) for k2 in ("MAE", "RMSE", "R2")},
                "per_cell_pre_eol_MAE": {c: float(np.mean(v)) for c, v in per_cell_pre.items()},
                "MAE_by_RUL_range": {n: (float(np.mean(np.concatenate(v))) if v else float("nan"))
                                     for n, v in bins.items()},
            }
        n_all = sum(len(sinks[0][c]["y"]) for c in cell_ids)
        n_post = sum(int((np.array(sinks[0][c]["y"]) == 0).sum()) for c in cell_ids)
        full[f"eol_{eol}"] = {"cells_info": info, "test_records": n_all, "post_eol_records": n_post,
                              "seeds": seeds, "models": res,
                              "predictions_seed42": sinks[0]}

        tag = f"EOL {eol} Ah"
        report += [f"## NASA PCoE, {tag}", "",
                   f"Test records (W=5 windows, 4 cells): {n_all}; post-EOL (RUL = 0): {n_post} "
                   f"({n_post / n_all:.1%}). Mean over 4 held-out cells, then over {len(seeds)} seeds.", "",
                   "| Model | MAE all | R2 all | MAE pre-EOL | RMSE pre-EOL | R2 pre-EOL | "
                   + " | ".join(f"MAE {b[0]}" for b in BINS) + " |",
                   "|---" * (6 + len(BINS)) + "|"]
        for m in SHOW:
            r = res[m]
            report.append(f"| {NAMES[m]} | {r['all']['MAE']:.1f} | {r['all']['R2']:.3f} | "
                          f"{r['pre_eol']['MAE']:.1f} | {r['pre_eol']['RMSE']:.1f} | {r['pre_eol']['R2']:.3f} | "
                          + " | ".join(f"{r['MAE_by_RUL_range'][b[0]]:.1f}" for b in BINS) + " |")
        report += ["", "Per-cell MAE before EOL (cycles):", "",
                   "| Model | " + " | ".join(cell_ids) + " |", "|---" * (1 + len(cell_ids)) + "|"]
        for m in SHOW:
            report.append(f"| {NAMES[m]} | " + " | ".join(
                f"{res[m]['per_cell_pre_eol_MAE'][c]:.1f}" for c in cell_ids) + " |")
        report.append("")

        # per-cell prediction curves, seed 42
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(10, 2.4), sharey=True)
        for ax, c in zip(axes, cell_ids):
            y = np.array(sinks[0][c]["y"]); x = np.arange(5, 5 + len(y))
            ax.plot(x, y, "k-", lw=1.6, label="True RUL")
            for m, st in [(R.HYB, "C3-"), ("RandomForest", "C2--"), ("XGBoost (matched)", "C1:"), ("LSTM", "C0-.")]:
                ax.plot(x, sinks[0][c][m], st, lw=1.0, label=NAMES[m])
            ax.set_title(c + (" (censored)" if info[c]["censored"] else ""), fontsize=8)
            ax.set_xlabel("Discharge cycle", fontsize=7); ax.tick_params(labelsize=7)
        axes[0].set_ylabel("RUL (cycles)", fontsize=7)
        axes[0].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        fp = os.path.join(figdir, f"nasa_curves_eol{int(eol * 10)}.png")
        fig.savefig(fp, dpi=300); plt.close(fig)
        report.append(f"Figure: {os.path.relpath(fp, R.ROOT)}\n")

    json.dump(full, open(os.path.join(out, "nasa_eol_breakdown.json"), "w"), indent=1)
    open(os.path.join(out, "nasa_eol_breakdown.md"), "w", encoding="utf-8").write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
