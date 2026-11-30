#!/usr/bin/env python3
"""Animated rollouts of a trained N1 at the three resolutions (GIF + stills).

From one start date t, on the C tile with the most ASIP: --members rollouts of
--lead days (mode A, w = 0 by default). One figure per variable and lead:
  row 1  CROSCIM: member 1 at C (whole tile), and its fine levels generated on
         demand (G_M^0, G_H^0, without the observations if w = 0) on the M and
         H zooms of the day-t ASIP crops (boxes on the coarser panels);
  row 2  "truth": the N0 analysis of day t + k (with all its observations), at
         C and on the same zooms;
  row 3  SIC: sea-ice extent (SIC > 0.15) of the tile, SIT: volume (SIC x SIT),
         CROSCIM (mean and range of the members), truth, persistence.
Only SIC exists at H (1 km): the SIT figure has the C and M columns. The fine
levels of every day use the same noise (coherent animation). Ice edge (SIC
0.15): CROSCIM orange, truth white dashed.

Output in --out: rollout_{SIC,SIT}_<date>.gif, still_{SIC,SIT}_<date>_t+<k>.png
and .pdf for --stills, series_<date>.json (extent, volume per lead).

Usage:
    sbatch scripts/submit_odyssey.sbatch scripts/rollout_movie.py --ckpt <N1 .ckpt> \\
        --start 2022-11-15 --lead 30 --members 4 --out <dir>
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(REPO)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from croscim import data as D  # noqa: E402
from croscim import grid as g  # noqa: E402
from croscim import rollout as R  # noqa: E402
from croscim.cascade import CROP_C, crop  # noqa: E402
from croscim.ocean import ocean_fraction_h  # noqa: E402
from croscim.transition import load_n1  # noqa: E402
from plot_panels import best_crops, best_tile, extent  # noqa: E402

FM, FH = g.factor("M", "C"), g.factor("H", "M")
CELL_KM2 = (g.DX_M["C"] / 1e3) ** 2
RES_KM = {lvl: g.DX_M[lvl] // 1000 for lvl in ("C", "M", "H")}


@torch.no_grad()
def fine_zoom(n0, b, z_c, psi, oy, ox, hy, hx, n_steps, seed, with_obs):
    """G_M^0 on the M zoom then G_H^0 on the H zoom, given (z_c, psi): (X_M [2, .., ..]
    SIC / SIT, X_H SIC [.., ..])."""
    dev = z_c.device
    nets = n0.ema.module
    keep = n0.keep_groups(1, dev, drop=False)
    if not with_obs:
        keep["h"] = torch.zeros_like(keep["h"])
    ctx = n0.encode(nets, b)
    t = lambda v: torch.tensor([v], device=dev)  # noqa: E731
    gen = torch.Generator(dev).manual_seed(seed)
    d_m = n0.sample_m(nets, ctx, b, z_c, psi, t(oy), t(ox), keep, n_steps, generator=gen)
    x_m = n0.x_m(z_c, d_m, b, t(oy), t(ox))
    x_m_h = crop(n0.coarse_h(x_m, b, t(oy), t(ox)), t(hy - oy), t(hx - ox), CROP_C["H"], FM * FH)
    d_h = n0.sample_h(nets, ctx, b, z_c, x_m_h, psi, t(hy), t(hx), keep, n_steps, generator=gen)
    return x_m[0, :2].float().cpu(), (x_m_h[:, :1] + d_h)[0, 0].float().cpu()


def series(sic, sit, w):
    """Extent (10^6 km^2, SIC > 0.15) and volume (10^3 km^3) of C fields [..., 64, 64], ocean weights w."""
    ext = ((sic > 0.15).float() * w).sum((-2, -1)) * CELL_KM2 / 1e6
    vol = (sic.clamp(0, 1) * sit.clamp_min(0) * w).sum((-2, -1)) * CELL_KM2 * 1e-3 / 1e3
    return ext, vol


def draw(var, k, dates, maps, curves, boxes, meta):
    """One figure (var, lead k) -> matplotlib Figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    levels = ("C", "M", "H") if var == "SIC" else ("C", "M")
    ncol = len(levels)
    fig = plt.figure(figsize=(3.6 * ncol + 0.6, 9.2))
    gs = fig.add_gridspec(3, ncol, height_ratios=[1, 1, 0.75], hspace=0.32, wspace=0.12)
    kw = (dict(cmap="Blues_r", vmin=0, vmax=1) if var == "SIC"
          else dict(cmap="viridis", vmin=0, vmax=meta["sit_max"]))
    im = None
    for i, who in enumerate(("CROSCIM", "truth")):
        for j, lvl in enumerate(levels):
            ax = fig.add_subplot(gs[i, j])
            field, land, ext = maps[who][lvl][var][k], maps["land"][lvl], maps["extent"][lvl]
            ax.set_facecolor("white")
            ax.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=2.5, interpolation="nearest")
            im = ax.imshow(np.where(land, np.nan, field), extent=ext, interpolation="nearest", **kw)
            if "SIC" in maps[who][lvl]:  # ice edges
                yy = np.linspace(ext[3], ext[2], field.shape[0])
                xx = np.linspace(ext[0], ext[1], field.shape[1])
                if who == "CROSCIM":
                    ax.contour(xx, yy, maps["CROSCIM"][lvl]["SIC"][k], [0.15], colors="orange", linewidths=0.9)
                ax.contour(xx, yy, maps["truth"][lvl]["SIC"][k], [0.15], colors="white", linewidths=0.8,
                           linestyles="--")
            for b_lvl in levels[j + 1:]:
                e = boxes[b_lvl]
                ax.add_patch(Rectangle((e[0], e[2]), e[1] - e[0], e[3] - e[2], fill=False, ec="red", lw=1))
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{RES_KM[lvl]} km", fontsize=11)
            if j == 0:
                ax.set_ylabel("CROSCIM" if who == "CROSCIM" else "Truth (N0 analysis)", fontsize=11)
    cax = fig.add_axes([0.92, 0.42, 0.012, 0.42])
    fig.colorbar(im, cax=cax, label="Sea-ice concentration" if var == "SIC" else "Sea-ice thickness (m)")
    ax = fig.add_subplot(gs[2, :])
    key, label = ("extent", "Extent (10$^6$ km$^2$)") if var == "SIC" else ("volume", "Volume (10$^3$ km$^3$)")
    c = curves[key]
    lead = np.arange(len(c["truth"]))
    ax.fill_between(lead, c["min"], c["max"], color="tab:orange", alpha=0.25, lw=0)
    ax.plot(lead, c["mean"], "-o", color="tab:orange", ms=3, label="CROSCIM (members: mean, range)")
    ax.plot(lead, c["truth"], "-o", color="k", ms=3, label="Truth (N0 analysis)")
    ax.plot(lead, c["pers"], ":", color="grey", label="Persistence")
    ax.axvline(k, color="tab:red", lw=1)
    ax.set_xlabel("Lead time (days)"), ax.set_ylabel(label)
    ax.set_xlim(0, len(lead) - 1)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)
    name = "Sea-ice concentration" if var == "SIC" else "Sea-ice thickness"
    fig.suptitle(f"{name}  ·  valid {dates[k]}\nforecast from {dates[0]}, lead time {k} d  ·  "
                 f"{meta['members']} members, w = {meta['w']:g}", fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.9, top=0.9, bottom=0.06)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="N1 checkpoint")
    ap.add_argument("--n0-ckpt", default=None)
    ap.add_argument("--root", default="/Odyssey/public/CROSCIM_dataset")
    ap.add_argument("--start", required=True)
    ap.add_argument("--lead", type=int, default=30)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--w", type=float, default=0.0)
    ap.add_argument("--n-steps", type=int, default=None)
    ap.add_argument("--raw-clip", action="store_true")
    ap.add_argument("--stills", type=int, nargs="+", default=[0, 7, 15, 30])
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n1 = load_n1(args.ckpt, args.n0_ckpt).to(dev).eval()
    n_steps = args.n_steps or n1.hparams.n_steps
    K = args.lead
    omega_h = ocean_fraction_h(os.path.join(REPO, "assets", "ne_10m_land.zip"))
    omega_t = torch.from_numpy(omega_h)
    omega_c = g.restrict(omega_t, torch.ones_like(omega_t), g.factor("H", "C"))[0].numpy()
    t0 = D.to_day(args.start)
    iy0, ix0 = best_tile(args.root, t0, omega_c)
    ds = D.CascadeDataset(args.root, [t0], omega_h, np.array([[iy0, ix0]]), train=False, horizon=K)
    raw = {k: v.to(dev) for k, v in torch.utils.data.default_collate([ds[0]]).items()}
    days = D.build_batch(raw)
    dates = [str(D.EPOCH + dt.timedelta(t0 + k)) for k in range(K + 1)]
    maps, curves, boxes, info = collect(n1, days, K, args.members, args.w, n_steps, args.raw_clip, iy0, ix0)
    meta = {"members": args.members, "w": args.w, "sit_max": info.pop("sit_max")}
    with open(os.path.join(args.out, f"series_{args.start}.json"), "w") as f:
        json.dump({"tile": [iy0, ix0], "dates": dates, **info,
                   **{f"{key}_{n}": np.asarray(v).tolist() for key, c in curves.items() for n, v in c.items()}},
                  f, indent=1)
    render(args.out, args.start, dates, maps, curves, boxes, meta, args.stills, args.fps)


def collect(n1, days, K, members, w, n_steps, raw_clip, iy0, ix0):
    """Rollouts, analyses and fine zooms of every lead: (maps, curves, boxes, info)."""
    n0, dev = n1.n0, days[0]["omega_c"].device
    oy, ox, hy, hx = best_crops(days[0])
    o = lambda v: torch.tensor([v])  # noqa: E731
    with torch.no_grad():
        runs = [R.rollout(n1, days, K, w=w, seed=s, sampler_steps=n_steps, bounded=not raw_clip)
                for s in range(members)]
        traj = torch.stack([z[0] for z, _ in runs]).float()            # [N, K+1, 12, 64, 64]
        psis = torch.stack([p[0] for _, p in runs]).float()
        maps = {"CROSCIM": {lvl: {"SIC": [], "SIT": []} for lvl in "CMH"},
                "truth": {lvl: {"SIC": [], "SIT": []} for lvl in "CMH"}}
        ana_c = []
        for k in range(K + 1):
            a, psi_a = n1.analysis(days[k], n_steps, torch.Generator(dev).manual_seed(100))
            ana_c.append(a[0].float().cpu())
            for who, z_c, psi, obs in (("CROSCIM", traj[0:1, k].to(dev), psis[0:1, k].to(dev), w > 0),
                                       ("truth", a, psi_a, True)):
                xm, xh = fine_zoom(n0, days[k], z_c, psi, oy, ox, hy, hx, n_steps, seed=7, with_obs=obs)
                zc = z_c[0].float().cpu()
                maps[who]["C"]["SIC"].append(zc[0].clamp(0, 1).numpy())
                maps[who]["C"]["SIT"].append(zc[1].clamp_min(0).numpy())
                maps[who]["M"]["SIC"].append(xm[0].clamp(0, 1).numpy())
                maps[who]["M"]["SIT"].append(xm[1].clamp_min(0).numpy())
                maps[who]["H"]["SIC"].append(xh.clamp(0, 1).numpy())
            print(f"t+{k}: fine levels done", flush=True)
    for who in ("CROSCIM", "truth"):
        del maps[who]["H"]["SIT"]
    ana_c = torch.stack(ana_c)                                          # [K+1, 12, 64, 64]
    traj = traj.cpu()
    w_c = days[0]["omega_c"][0].float().cpu()
    om_h = days[0]["omega_h"][:1].float().cpu()
    land_m = F.avg_pool2d(crop(om_h, o(oy), o(ox), CROP_C["M"], FM * FH)[None], FH)[0, 0].numpy() <= 0.5
    maps["land"] = {"C": w_c.numpy() <= 0.5, "M": land_m,
                    "H": crop(om_h, o(hy), o(hx), CROP_C["H"], FM * FH)[0].numpy() <= 0.5}
    maps["extent"] = {"C": extent(iy0, ix0, D.N_C), "M": extent(iy0, ix0, CROP_C["M"], oy, ox),
                      "H": extent(iy0, ix0, CROP_C["H"], hy, hx)}
    boxes = {"M": maps["extent"]["M"], "H": maps["extent"]["H"]}
    fc_e, fc_v = series(traj[:, :, 0], traj[:, :, 1], w_c)             # [N, K+1]
    an_e, an_v = series(ana_c[:, 0], ana_c[:, 1], w_c)
    curves = {}
    for key, fc, an in (("extent", fc_e, an_e), ("volume", fc_v, an_v)):
        p = fc[:, 0].mean()                                             # persistence: the members at t
        curves[key] = {"mean": fc.mean(0).numpy(), "min": fc.amin(0).numpy(), "max": fc.amax(0).numpy(),
                       "truth": an.numpy(), "pers": np.full(K + 1, float(p))}
    sit_all = np.concatenate([np.ravel(v) for who in ("CROSCIM", "truth") for v in maps[who]["C"]["SIT"]])
    info = {"crops": [oy, ox, hy, hx], "members_extent": fc_e.tolist(), "members_volume": fc_v.tolist(),
            "sit_max": max(0.5, float(np.nanpercentile(sit_all, 99)))}
    return maps, curves, boxes, info


def render(out, start, dates, maps, curves, boxes, meta, stills, fps):
    """GIF per variable over the leads, stills (png + pdf) at the given leads."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    adaptive = getattr(getattr(Image, "Palette", Image), "ADAPTIVE", None)
    K = len(dates) - 1
    for var in ("SIC", "SIT"):
        frames = []
        for k in range(K + 1):
            fig = draw(var, k, dates, maps, curves, boxes, meta)
            if k in stills:
                for ext in ("png", "pdf"):
                    fig.savefig(os.path.join(out, f"still_{var}_{start}_t+{k}.{ext}"), dpi=200)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=90)
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).convert("P", palette=adaptive))
        path = os.path.join(out, f"rollout_{var}_{start}.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
        print(f"{path}: {len(frames)} frames", flush=True)


if __name__ == "__main__":
    main()
