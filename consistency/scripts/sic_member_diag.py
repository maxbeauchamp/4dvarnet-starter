"""(ICML) Texture diagnostics of SIC ensemble members against ASIP, from the FIG_DUMP files of a SIC notebook.

For every window and day of the window, on ASIP-valid pixels:
  * rough_member / rough_mean: semivariogram at a 2-pixel lag (mean of x and y) of a member (mean over members) and
    of the ensemble mean, divided by ASIP's (1 = ASIP's roughness; >1 = speckle / Gaussian texture);
  * frac_out: share of member values outside [0, 1];
  * bias: ensemble mean minus ASIP;  spread / rmse: ensemble spread and RMSE of the mean.
Writes one row per (window, day) and a final row 'all' (mean over windows and days).

    python sic_member_diag.py --glob 'results/SIC/figdump/VarDynCM_sic_icml_win*.npz' --out results/SIC/diag_icml.csv
"""
import argparse
import glob

import numpy as np
import pandas as pd


def semivario(x, valid, lag):
    out = []
    for ax in (-1, -2):
        n = x.shape[ax]
        a, b = np.take(x, range(0, n - lag), axis=ax), np.take(x, range(lag, n), axis=ax)
        v = np.take(valid, range(0, n - lag), axis=ax) & np.take(valid, range(lag, n), axis=ax)
        if v.any():
            out.append(0.5 * np.mean(((a - b) ** 2)[v]))
    return np.mean(out) if out else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lag", type=int, default=2)
    args = ap.parse_args()
    files = sorted(glob.glob(args.glob))
    if not files:
        raise SystemExit(f"no file matches {args.glob}")
    rows = []
    for f in files:
        z = np.load(f)
        g, m = z["gt"].astype(np.float32), z["members"].astype(np.float32)
        mean = m.mean(0)
        for k in range(g.shape[0]):
            v = np.isfinite(g[k])
            if v.sum() < 100:
                continue
            gk = np.nan_to_num(g[k])
            ra = semivario(gk, v, args.lag)
            rows.append(dict(
                window=int(z["window"]), day=k + 1,
                rough_member=np.mean([semivario(m[i, k], v, args.lag) for i in range(m.shape[0])]) / ra,
                rough_mean=semivario(mean[k], v, args.lag) / ra,
                frac_out=float(((m[:, k][:, v] < 0) | (m[:, k][:, v] > 1)).mean()),
                bias=float((mean[k] - g[k])[v].mean()),
                spread=float(np.sqrt(m[:, k].var(0)[v].mean())),
                rmse=float(np.sqrt(((mean[k] - g[k])[v] ** 2).mean())),
            ))
    df = pd.DataFrame(rows)
    allrow = df.drop(columns=["window", "day"]).mean().to_dict()
    allrow.update(window="all", day="all")
    df = pd.concat([df, pd.DataFrame([allrow])], ignore_index=True)
    df.to_csv(args.out, index=False)
    print(df.groupby("day").mean(numeric_only=True).round(3).to_string())
    print("all:", {k: round(v, 3) for k, v in allrow.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
