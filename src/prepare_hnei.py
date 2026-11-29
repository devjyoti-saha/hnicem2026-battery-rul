"""Split the HNEI cycle-level table into one file per cell.

Input : data/HNEI/Final_Database.csv (included in this repository). It is the
        same 15,064-row table as the Kaggle file "Battery_RUL.csv" (I. Viñuales,
        CC0, https://www.kaggle.com/datasets/ignaciovinuales/battery-remaining-useful-life-rul),
        plus the column "Total time (s)", which the Kaggle copy does not have
        and the pipeline uses. The cycling data come from HNEI (Devie et al.,
        Energies 11(5):1031, 2018).
Output: data/HNEI/HNEI_<cell>_features.csv for the 14 cells.

The table holds the 14 cells one after another; a new cell starts where
Cycle_Index drops back. Cells are named a..t in file order (the letters used in
the paper's figures). The RUL label is the one shipped in the table and equals
(last recorded cycle index of the cell) - (cycle index): the last recorded cycle
is treated as end-of-life (RUL = 0); no capacity threshold is applied.
Each cell has 25-61 missing cycle indices (in 5-12 gaps); labels still follow
the index, and windows run over consecutive recorded rows.
--check compares the result with existing per-cell files.
"""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HNEI = os.path.join(ROOT, "data", "HNEI")
CELLS = list("abcdefgjlnopst")
COLS = ["Cycle_Index", "Discharge Time (s)", "Decrement 3.6-3.4V (s)", "Max. Voltage Dischar. (V)",
        "Min. Voltage Charg. (V)", "Time at 4.15V (s)", "Time constant current (s)",
        "Charging time (s)", "Total time (s)", "RUL"]


def load_table():
    df = pd.read_csv(os.path.join(HNEI, "Final_Database.csv"))
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        sys.exit(f"Final_Database.csv lacks {missing} (the Kaggle copy has no 'Total time (s)'; "
                 "use the file shipped in this repository)")
    return df[COLS]


def split_cells(df):
    start = np.r_[0, np.where(np.diff(df["Cycle_Index"].values) < 0)[0] + 1, len(df)]
    if len(start) - 1 != len(CELLS):
        sys.exit(f"expected {len(CELLS)} cells, found {len(start) - 1}")
    return {c: df.iloc[a:b].reset_index(drop=True) for c, a, b in zip(CELLS, start[:-1], start[1:])}


def main():
    check = "--check" in sys.argv
    for c, d in split_cells(load_table()).items():
        last = d["Cycle_Index"].max()
        assert np.allclose(d["RUL"], last - d["Cycle_Index"]), f"cell {c}: RUL != last cycle - cycle"
        fp = os.path.join(HNEI, f"HNEI_{c}_features.csv")
        n_missing = int(last - len(d))
        if check:
            old = pd.read_csv(fp, index_col=0).reset_index(drop=True)[COLS]
            same = old.shape == d.shape and np.allclose(old.values, d.values, equal_nan=True)
            print(f"{c}: {len(d)} rows, last cycle {int(last)}, {n_missing} missing indices, "
                  f"identical to existing file: {same}")
        else:
            d.to_csv(fp)
            print(f"{c}: {len(d)} rows, end-of-life = cycle {int(last)}, {n_missing} missing indices -> {fp}")


if __name__ == "__main__":
    main()
