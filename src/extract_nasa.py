"""
Extract per-discharge-cycle features from NASA PCoE .mat files (B0005/6/7/18).
Produces data/NASA/nasa_<cell>.csv with cycle-level features, SOH, and RUL.

EOL threshold = 1.4 Ah (70% of 2.0 Ah nominal), per NASA/deck convention.
RUL = number of discharge cycles remaining until capacity first reaches EOL.
SOH = capacity / initial_capacity.
"""
import os, glob
import numpy as np
import pandas as pd
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NASA = os.path.join(ROOT, "data", "NASA")
EOL_AH = 1.4

def _f(x):
    """Flatten a matlab field to a 1-D numpy array of floats."""
    return np.asarray(x).astype(float).ravel()

def extract_cell(matpath):
    cell = os.path.splitext(os.path.basename(matpath))[0]   # e.g. B0005
    m = sio.loadmat(matpath, squeeze_me=True, struct_as_record=False)
    obj = m[cell]
    cycles = obj.cycle
    rows = []
    for cyc in np.atleast_1d(cycles):
        if str(cyc.type) != "discharge":
            continue
        d = cyc.data
        try:
            V = _f(d.Voltage_measured); I = _f(d.Current_measured)
            T = _f(d.Temperature_measured); t = _f(d.Time)
            cap = float(np.asarray(d.Capacity).ravel()[0])
        except Exception:
            continue
        if cap <= 0 or len(V) < 5:
            continue
        amb = float(getattr(cyc, "ambient_temperature", 24))
        rows.append({
            "ambient_temp": amb,
            "capacity": cap,
            "discharge_time": float(t[-1]),
            "mean_voltage": float(np.mean(V)),
            "min_voltage": float(np.min(V)),
            "max_voltage": float(np.max(V)),
            "mean_current": float(np.mean(I)),
            "mean_temp": float(np.mean(T)),
            "max_temp": float(np.max(T)),
            # time spent below 3.2 V (deep-discharge region) -> aging indicator
            "time_below_3p2V": float(t[V < 3.2][-1] - t[V < 3.2][0]) if np.any(V < 3.2) else 0.0,
        })
    df = pd.DataFrame(rows).reset_index(drop=True)
    df.insert(0, "Cycle_Index", np.arange(1, len(df) + 1))
    df["SOH"] = df["capacity"] / df["capacity"].iloc[0]
    # RUL: cycles until capacity first <= EOL
    cap = df["capacity"].values
    below = np.where(cap <= EOL_AH)[0]
    eol_idx = below[0] if len(below) else len(cap) - 1
    df["RUL"] = np.clip(eol_idx - np.arange(len(cap)), 0, None)
    return cell, df

def main():
    out = {}
    for mp in sorted(glob.glob(os.path.join(NASA, "B*.mat"))):
        cell, df = extract_cell(mp)
        csv = os.path.join(NASA, f"nasa_{cell}.csv")
        df.to_csv(csv, index=False)
        out[cell] = df
        print(f"{cell}: {len(df)} discharge cycles | cap {df['capacity'].iloc[0]:.3f}->"
              f"{df['capacity'].iloc[-1]:.3f} Ah | RUL max {int(df['RUL'].max())} | "
              f"SOH {df['SOH'].iloc[-1]:.3f}")
    return out

if __name__ == "__main__":
    main()
