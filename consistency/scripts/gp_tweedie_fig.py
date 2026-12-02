"""GP: alignment of the jump to the data end with the exact Tweedie direction (Proposition, part i), versus the
noise level s. Left: VarCM (jump to t'=0); right: DynVarCM spin-up (jump to the initial condition). Cosine and
slope <r, d> / <d, d> of the jump residual r = g - x~ against d = D_s(x~) - x~ (exact denoiser), unobserved pixels.

    python gp_tweedie_fig.py DIAG_DIR OUT.pdf
"""
import sys
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

D, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
fig, axs = plt.subplots(2, 2, figsize=(3.4, 2.7), sharex="col")
sets = [
    (0, "VarCM", "t", [("diag_tweedie_VarCM.csv", "single trajectory", "#999999", "--"),
                       ("diag_tweedie_VarCM_sim.csv", "simulated trajectories", "#2e8b57", ":")]),
    (1, "DynVarCM spin-up", "tau", [("diag_spinup_DynVarCM.csv", "single trajectory", "#999999", "--"),
                                    ("diag_spinup_DynVarCM_sim.csv", "simulated", "#2a6fb0", ":"),
                                    ("diag_spinup_DynVarCM_spsim.csv", "simulated + spin-up consistency", "#2a6fb0", "-")]),
]
for j, title, key, files in sets:
    for f, lab, col, ls in files:
        d = pd.read_csv(f"{D}/{f}").groupby(key)[["s", "cos", "slope"]].mean()
        kw = dict(color=col, ls=ls, marker="o", ms=2.5, lw=1.2, label=lab)
        axs[0, j].plot(d.s, d.cos, **kw)
        axs[1, j].plot(d.s, d.slope, **kw)
    axs[0, j].set_title(title, fontsize=8)
    axs[1, j].set_xlabel(r"noise level $s$")
    axs[1, j].axhline(1.0, color="k", lw=0.6, ls=":")
    axs[0, j].set_ylim(0, 1.02); axs[1, j].set_ylim(0, 4)
    for a in axs[:, j]:
        a.set_xscale("log"); a.grid(alpha=0.3, lw=0.4)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
axs[0, 0].set_ylabel("cosine"); axs[1, 0].set_ylabel("slope")
from matplotlib.lines import Line2D
h = [Line2D([], [], color="#999999", ls="--", marker="o", ms=2.5, lw=1.2, label="single trajectory (submitted)"),
     Line2D([], [], color="#2a6fb0", ls=":", marker="o", ms=2.5, lw=1.2, label="simulated trajectories"),
     Line2D([], [], color="#2a6fb0", ls="-", marker="o", ms=2.5, lw=1.2, label="+ spin-up consistency")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=5.5, bbox_to_anchor=(0.5, -0.01),
           handlelength=2.2, columnspacing=0.8)
fig.tight_layout(pad=0.3, rect=(0, 0.06, 1, 1))
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
