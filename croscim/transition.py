"""
transition.py
=============
N1, the transition network of the CROSCIM cascade (formulation section 5;
brief phase 6), trained for mode A: only G_C^1 advances
Z_C = (X_C, S_C, psi_C) by Delta = 1 day,

    Z_C^{t+1} ~ p(Z_C^{t+1} | Z_C^t, mu Y_(t, t+1], F_{t:t+1})

Initialised from N0: the observation encoders are copied from the N0 EMA
(frozen at first), G_C^1 starts from the G_C^0 weights wherever the shapes
match. The previous state enters through a state encoder E^s with three
groups (X, S, psi) that can each be dropped (diagnostics I^up / I^down).

Training: the input state at t is a sample of N0 (no dense truth exists);
obs availability mu ~ Bernoulli(p_obs); pushforward over K steps (the input of
step k is a sample of step k-1, without gradient), with a curriculum
K = 1 .. k_max; targets at t+k are X^, S^ (Y^tgt of day t+k) and
psi^ = Psi_bar(h_C^{t+k}) from the N0 EMA encoder, where observed:

    L = sum_k gamma^{k-1} [L_X + lambda_S L_S + lambda_psi L_psi^dyn]_{t+k}

Options (v6, N1b; all False for the former checkpoints):
  increment    G_C^1 generates the increment Z^{t+1} - Z^t (normalised; psi
               included), censored so that Z^{t+1} stays within the physical
               bounds: doing nothing is persistence (the v6 N1 regressed to a
               mean state from the first step, worse than persistence);
  state_input  the normalised previous state (and psi) enters as such, besides
               its encoding E^s (same group dropout);
  raw_obs      the gridded CIMR (SIC, SIT, masks) of the day enters
               uncompressed, as raw_days for G_C^0 (the encoder compresses it:
               the v6 N1 barely used the observations, w = 1 ~ w = 0).
  bg_sigma     background term (N1c): where a channel has no target at t+k, its
               target is its own previous state, with the scale floor bg_sigma
               (normalised units), as the background term of 4D-Var. Without it
               S_C (targets only where the held-out ASIP passes cover) was
               resampled at random each step, and accumulated as a random walk
               with the increment (the N1b rollouts became noise).
  analysis_steps  Heun steps of the initial N0 analysis at training (default:
               push_steps; inference uses n_steps: noisier training states).
  weak_targets False (N1d): no weak CIMR targets (SIC, SIT) in N1, the
               background term takes over where ASIP / CRISTAL do not observe;
               the open-water zeros stay. CIMR is lower than ASIP: as a target
               everywhere it pulled the free forecast towards CIMR, day after
               day (the N1c tile lost ice at every step).
  inc_scale    (N1f) the increment is generated in units of inc_scale x the
               state scale: with the state normalisation (SIC: identity) the
               flow started from a noise ~10x the daily increments, and the
               residual, cut one-sided at the bounds (SIC 0 / 1), pulled pack
               ice down and open water up at every step (the smoothing).
  weak_sic     False (N1j): no weak CIMR SIC target in N1 (the thin-SIT one is
               kept): with the observations dropped from the conditioning the
               model still had to reach CIMR, ~0.03 below the state, and learnt
               a blind negative SIC increment; the free forecasts drifted
               linearly through CIMR (~-0.015 / day, March as December; half
               of it at w = 1). The background takes over off the ASIP passes.
               "seen" (N1k): the weak CIMR SIC target only in the steps whose
               conditioning has the observations of the day (group h kept):
               N1j ignored them (w = 1 = w = 0); without them, the background.
               It overshot CIMR (~0.03 below the ASIP-consistent state): the
               model learnt "see CIMR -> lower SIC", w = 0 degraded too.
  dense_targets  (N1m) wherever no strict target (ASIP, CRISTAL, open-water
               zeros), the target at t+k is the N0 (EMA) analysis of that day
               with all its observations: mean of dense_members samples
               (dense_steps Heun steps, the day-to-day sample noise averaged
               out), floor dense_sigma; replaces the weak CIMR targets and the
               background. Dense, ASIP-consistent targets: the tendency
               (freeze-up, melt, SIT growth) is learnt where it is observed,
               for long rollouts (N1j only learnt the drift: zero increment
               off the ASIP passes).
  dense_paired (N1n) the initial analysis and the dense targets of one
               rollout drawn from the same initial noise: independent samples
               differ from one day to the next by the N0 uncertainty (SIT:
               tens of cm), N1m learnt it as daily increments, a random walk
               pushed up at 0 (SIT, snow, open-water SIC) and down at 1 (pack):
               volume x1.5-2 in 30 days, ice appearing in open water.
  dense_increment  (N1o) at step k the dense target is the step's input state
               plus the paired N0 change z_in + (A_t+k - A_t+k-1) (clipped to
               the bounds), not A_t+k: k = 1 as N1n; for k >= 2 the input is
               the model's own sample, far from the paired chain, and N1n
               learnt that gap (the N0 SIT uncertainty) as the daily law: one
               step from A_t had a SIT spread of 0.3-0.5 m (true change
               ~0.05 m), thin ice +0.13 m, thick -0.31 m, volume x2-3 in 30 days.
  tobit_margin (N1r) {variable: margin in physical units}, with tobit: a
               target at a bound is censored on [lo - margin, lo] (or [hi, hi +
               margin]) instead of (-inf, lo]. One step of N1q from the
               analysis followed the SIC tendency in every season, but thin-ice
               and edge SIT fell 0.01-0.04 m / day too fast (July thin ice
               -0.044 vs -0.002; November -0.007 vs +0.017) and open-water SIC
               was pulled down: plain Tobit let the predictions at a zero
               target sink freely (raw open-water SIT -0.3 to -1.3 m), and the
               network carried that pull onto the thin ice next to them.
  ow_thickness (N1s) open water carries no thickness: no SIT / HS loss where
               the step's SIC target (or background) is open water (<=
               OPEN_WATER_SIC), and every step sets SIT = HS = 0 there (the
               rule of the open-water targets in the data). With plain Tobit
               the zero SIT targets of open water pulled the thin ice next to
               them down (N1q: July thin ice -0.044 m / day vs -0.002); a
               censoring margin instead (N1r) made a law as wide as the margin
               at the bound, clipped by the sampler: open water gained
               +0.10 m of SIT a day.
  tobit_vars   (N1u) the Z channels censored by tobit (None: all). One step
               of N1s / N1t from the analysis: the raw (unbounded) samples of
               thin and edge ice SIT fell 0.04-0.12 m / day too fast in March,
               July and November (freeze-up: target +0.017, raw -0.05 to -0.06),
               27-50 % of them below 0; the sampler bounds even pulled them
               up: the learnt law, not the sampling. Tobit lets a zero SIT target
               push the latent law below 0 at no cost; with ow_thickness the
               open water no longer needs it (SIT = 0 there after each step).
               ["SIC"]: SIT / HS targets at 0 are plain values.
  lambda_sic   (N1v) weight of the SIC NLL in L_X (the SIT / HS terms keep 1;
               L_X stays the mean over the channels with data, so the logged
               X / loss are not comparable with lambda_sic = 1). One step of
               N1u / N1u2 from the analysis: SIT fixed, but the raw SIC
               tendency fell to ~20 % of the target on thin / edge ice in March
               (N1t ~75 %) and ~25 % at the November edge; 25 more epochs
               (N1u2, converged) brought July to ~70 % only.
  extra_forcing (N1t) {ssrd, strd, tp, toa: [mean, std]}: N0 and N1 also read
               the ERA5 radiation (ssrd, strd), precipitation (tp) and the
               daily top-of-atmosphere insolation (data extra_forcing), new
               input weights of e_f at zero (extend_forcing); the e_f copy in
               N1 trains even with freeze_encoders. N1s followed the melt and
               the freeze-up at 30-60 % of their amplitude with t2m, msl and
               the winds as its only forcing.
  finetune_n0  (N1t) N0 trains with N1, at lr_n0: loss + lambda_n0 x the N0
               loss on one day of the sequence; the analyses and dense targets
               come from its EMA (no gradient), so they move slowly.
  dense_relax_days  (N1p) tau: the dense increment target is also relaxed
               towards the analysis, + r (A_t+k-1 - z_in), r = 1 - exp(-1 / tau)
               (none: r = 0, N1o; r = 1: N1n). N1o was stable but learnt no SIC
               tendency (Oct / Nov freeze-up: area 0.40 -> 0.42, analysis 0.55;
               March pack lost ice): the daily mean change (~0.01) is small
               against the pixel noise and nothing pulled a lagging rollout
               back; with r the signal grows with the lag, the N0 uncertainty
               enters at r only.
  inc_scale_sic  (N1i) inc_scale of the SIC channel alone (default inc_scale):
               the per-step SIC noise of N1h (spread 0.1-0.2 inside the pack),
               stuck against SIC = 1 and carried on by the background (the
               previous state), walked the pack down ~sigma sqrt(k), in March
               (training) as in November / December.
  bg_advect    (N1e) the increment (and the background) are relative to the
               previous state moved along the free drift of the day,
               alpha R(-theta) u10 (ERA5 along the grid axes), alpha and theta
               learned end to end; the moved state also enters the conditioning.
  warp_mode    (N1g) interpolation of that move: "bilinear" (N1f) diffuses
               (~half a C cell a day: the N1f rollouts lost their texture day
               after day), "bicubic" much less; clipped to the bounds.
  tobit        (N1h) Tobit censoring of the targets at a bound (Generator.loss):
               with the former rule the rollouts lost pack ice and iced open
               water a little more each day (N1g, bias by class of the initial
               state: pack -0.09 at lead 1 to -0.29, open water +0.10 to +0.15,
               persistence ~0).
"""

from __future__ import annotations

import copy

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch import Tensor

import math

from . import grid as g
from .cascade import (N_S, N_X, N_Z, Z_NAMES, LitCascadeN0, _warp, drift_displacement, extend_forcing, make_ema,
                      strict_mask, tile_pos)
from . import data as D
from .data import N_C
from .encoders import DenseEncoder
from .generators import Generator, channel_mean

STATE_GROUPS = ("x", "s", "psi")


def only_last_day(b: dict) -> dict:
    """Context of one transition step: observations of the last day only,
    forcing of the last two days (F_{t:t+1})."""
    out = dict(b)
    out.pop("_adv", None)  # N0's moved observations: recomputed (day t only: not moved)
    for k in ("in_C_cimr_w", "in_M_asip_w", "in_H_w"):
        w = b[k].clone()
        w[:, :-1] = 0
        out[k] = w
    out["pts_valid"] = b["pts_valid"] & (b["pts"][..., 4] == 0)
    f = b["f_C"].clone()
    f[:, :-2] = float("nan")
    out["f_C"] = f
    return out


def load_matching(dst: nn.Module, src: nn.Module) -> int:
    """Copy the tensors of src into dst wherever names and shapes match."""
    sd, own = src.state_dict(), dst.state_dict()
    match = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    dst.load_state_dict(match, strict=False)
    return len(match)


def load_n0(path: str) -> LitCascadeN0:
    """N0 from one of our own checkpoints (hparams + state_dict); explicit
    weights_only=False since the hparams hold Hydra configs (torch >= 2.6
    refuses them by default)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    n0 = LitCascadeN0(**ckpt["hyper_parameters"])
    n0.load_state_dict(ckpt["state_dict"])
    return n0


def load_n1(path: str, n0_ckpt: str | None = None) -> "LitCascadeN1":
    """N1 from one of our own checkpoints. The N0 it was built from is rebuilt
    from its checkpoint (hparam n0_ckpt, or `n0_ckpt` if that file moved),
    then every weight, N0 included, is restored from the N1 checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = dict(ckpt["hyper_parameters"])
    if n0_ckpt is not None:
        hp["n0_ckpt"] = n0_ckpt
    n1 = LitCascadeN1(**hp)
    n1.load_state_dict(ckpt["state_dict"])
    return n1


class N1Nets(nn.Module):

    def __init__(self, n0: LitCascadeN0, swin: dict, n_extra: int = 0):
        super().__init__()
        d, d_psi = n0.hparams.d, n0.hparams.d_psi
        self.enc = copy.deepcopy(n0.ema.module)
        for name in ("gen", "down_m", "down_h"):
            delattr(self.enc, name)
        for p in self.enc.parameters():
            p.requires_grad_(True)
        self.e_state = DenseEncoder(N_Z + d_psi + len(STATE_GROUPS), d)
        self.gen = Generator(N_Z + d_psi, 3 * d + 5 + n_extra, (N_C, N_C), 32., swin)
        self.n_loaded = load_matching(self.gen, n0.ema.module.gen["C"])


def zero_ow_thickness(z: Tensor) -> Tensor:
    """SIT = HS = 0 wherever SIC <= OPEN_WATER_SIC (physical z), as the open-water targets."""
    ow = z[:, Z_NAMES.index("SIC")] <= D.OPEN_WATER_SIC
    z = z.clone()
    for name in ("SIT", "HS"):
        z[:, Z_NAMES.index(name)] = torch.where(ow, torch.zeros_like(ow, dtype=z.dtype), z[:, Z_NAMES.index(name)])
    return z


class LitCascadeN1(pl.LightningModule):

    def __init__(self, n0_ckpt: str | None = None, n0: LitCascadeN0 | None = None, swin: dict | None = None,
                 k_max=7, curriculum_epochs=10, p_obs=0.7, p_null=0.1, gamma=0.9, lambda_s=1.0, lambda_psi=1.0,
                 freeze_encoders=True, push_steps=4, n_steps=20, lr=1e-4, betas=(0.9, 0.995),
                 lr_scheduler_start_factor=1e-5, lr_scheduler_iters=20_000, ema_decay=0.999, n_members=8,
                 score_every=5, n_score_batches=10, increment=False, state_input=False, raw_obs=False,
                 bg_sigma=None, analysis_steps=None, weak_targets=True, inc_scale=None, bg_advect=False,
                 inc_scale_sic=None, weak_sic=True,
                 drift_init=(0.015, 15.0), warp_mode="bilinear", tobit=False,
                 dense_targets=False, dense_members=2, dense_steps=8, dense_sigma=0.05, dense_paired=False,
                 dense_increment=False, dense_relax_days=None, tobit_margin=None, ow_thickness=False,
                 extra_forcing=None, finetune_n0=False, lambda_n0=0.1, lr_n0=1e-5, tobit_vars=None,
                 lambda_sic=1.0):
        super().__init__()
        self.save_hyperparameters(ignore=["n0"])
        n0 = load_n0(n0_ckpt) if n0 is None else n0
        n0.eval()
        for p in n0.parameters():
            p.requires_grad_(False)
        if finetune_n0:  # every level, whatever the N0 phase froze (the EMA copy stays frozen)
            n0.levels = ("C", "M", "H")
            for p in n0.nets.parameters():
                p.requires_grad_(True)
        if extra_forcing is not None:
            extend_forcing(n0, dict(extra_forcing))
        self.n0, self.nrm = n0, n0.nrm
        self.d_psi = n0.hparams.d_psi
        n_extra = (N_Z + self.d_psi if state_input else 0) + (4 if raw_obs else 0) + (N_Z + self.d_psi if bg_advect else 0)
        self.nets = N1Nets(n0, swin if swin is not None else n0.hparams.swin["C"], n_extra)
        if freeze_encoders:
            for p in self.nets.enc.parameters():
                p.requires_grad_(False)
            for p in self.nets.enc.e_f.parameters() if extra_forcing is not None else ():
                p.requires_grad_(True)  # the new forcing channels must be learnt
        self.ema = make_ema(self.nets, ema_decay)
        lo = torch.cat([self.nrm.z_lo, torch.full((1, self.d_psi, 1, 1), -float("inf"))], 1)
        hi = torch.cat([self.nrm.z_hi, torch.full((1, self.d_psi, 1, 1), float("inf"))], 1)
        self.register_buffer("lo", lo, persistent=False)
        self.register_buffer("hi", hi, persistent=False)
        if bg_advect:  # free drift: log alpha, theta (rad, to the right)
            self.drift = nn.Parameter(torch.tensor([math.log(drift_init[0]), math.radians(drift_init[1])]))

    def train(self, mode: bool = True):
        """The frozen N0 and the EMA copy always stay in eval mode (finetune_n0:
        the N0 nets train as in N0, their EMA stays in eval mode)."""
        super().train(mode)
        self.n0.eval()
        if self.hparams.get("finetune_n0", False):
            self.n0.nets.train(mode)
        self.ema.eval()
        return self

    # ----------------------------------------------------------- one step

    def k_now(self, n_days: int) -> int:
        return min(self.hparams.k_max, 1 + self.current_epoch // self.hparams.curriculum_epochs, n_days - 1)

    def keep(self, bsz: int, device, train: bool) -> dict:
        p = self.hparams.p_null if train else 0.0
        keep = {k: torch.rand(bsz, device=device) >= p for k in ("h", "f", *STATE_GROUPS)}
        if train:
            keep["h"] &= torch.rand(bsz, device=device) < self.hparams.p_obs  # mu ~ Bernoulli(p_obs)
        return keep

    def cond(self, nets: N1Nets, b: dict, z: Tensor, psi: Tensor, keep: dict, base: Tensor | None = None):
        """c_C^1 = (h_C of the day, f, E^s(Z^t)); z physical, psi latent."""
        ctx = self.n0.encode(nets.enc, only_last_day(b))
        zn = self.nrm.z(z)
        k = {n: keep[n].to(zn).view(-1, 1, 1, 1) for n in keep}
        flags = [k[n].expand(-1, 1, *zn.shape[-2:]) for n in STATE_GROUPS]
        x_s = torch.cat([zn[:, :N_X] * k["x"], zn[:, N_X:] * k["s"], psi * k["psi"], *flags], 1)
        e_s = nets.e_state(x_s, torch.ones_like(b["omega_c"], dtype=torch.bool))
        parts = [ctx["h_C"] * k["h"], ctx["f"] * k["f"], e_s, k["h"].expand(-1, 1, *zn.shape[-2:]),
                 k["f"].expand(-1, 1, *zn.shape[-2:]), b["omega_c"][:, None], tile_pos(b)]
        if self.hparams.state_input:
            parts.append(x_s[:, :N_Z + self.d_psi])
        if self.hparams.raw_obs:
            m = b["in_C_cimr_w"][:, -1] > 0
            raw = torch.cat([torch.where(m, self.nrm(b["in_C_cimr"][:, -1], ("SIC", "SIT"), 1), 0.0), m.to(zn)], 1)
            parts.append(raw * k["h"])
        if self.hparams.bg_advect:  # the moved state, same group dropout as the state
            parts.append(torch.cat([base[:, :N_X] * k["x"], base[:, N_X:N_Z] * k["s"], base[:, N_Z:] * k["psi"]], 1))
        cond = torch.cat(parts, 1)
        return cond, (b["omega_c"] > 0)[:, None].to(cond)

    def state_n(self, z: Tensor, psi: Tensor) -> Tensor:
        """Normalised (Z, psi)."""
        return torch.cat([self.nrm.z(z), psi], 1)

    def base(self, b: dict, z: Tensor, psi: Tensor) -> Tensor:
        """The state the increment is added to (and the background): the normalised
        previous state, moved along the free drift of the day with bg_advect
        (cells whose departure point is not ocean of the tile keep their value)."""
        s0 = self.state_n(z, psi)
        if not self.hparams.bg_advect:
            return s0
        disp = drift_displacement(b["f_C"][:, -2:], self.drift[0].exp(), self.drift[1])[:, :1]  # t+k-1 -> t+k
        w = (b["omega_c"] > 0)[:, None, None].expand(-1, 1, s0.shape[1], -1, -1).to(s0)
        val, den = _warp(s0[:, None], w, disp, g.DX_M["C"], self.hparams.get("warp_mode", "bilinear"))
        val = torch.minimum(torch.maximum(val[:, 0], self.lo), self.hi)  # bicubic overshoots
        return torch.where(den[:, 0] > 0.5, val, s0)

    def tobit_margin(self) -> Tensor | None:
        """tobit_margin in the latent units of step_loss (normalised, / inc_sc
        with increment); inf for the other channels."""
        tm = self.hparams.get("tobit_margin")
        if not tm:
            return None
        phys = torch.full_like(self.lo, float("inf"))
        for name, v in tm.items():
            phys[:, Z_NAMES.index(name)] = float(v)
        std = torch.cat([self.nrm.z_std, torch.ones_like(self.lo[:, N_Z:])], 1)
        return phys / std / (self.inc_sc() if self.hparams.increment else 1.0)

    def temp_scale(self, temp: float, temp_vars=None) -> Tensor | None:
        """Initial-noise scale of the sampler: temp on the Z channels in temp_vars
        (None: all Z), 1 on psi; None when temp = 1."""
        if temp == 1.0:
            return None
        t = torch.ones(1, self.lo.shape[1], 1, 1, device=self.lo.device)
        for i, name in enumerate(Z_NAMES):
            if temp_vars is None or name in temp_vars:
                t[:, i] = temp
        return t

    def tobit_censor(self) -> Tensor | None:
        """Channels censored by tobit (tobit_vars; None: all): [1, N_Z + d_psi, 1, 1] bool."""
        tv = self.hparams.get("tobit_vars")
        if tv is None:
            return None
        c = torch.zeros(1, self.lo.shape[1], 1, 1, dtype=torch.bool, device=self.lo.device)
        for name in tv:
            c[:, Z_NAMES.index(name)] = True
        return c

    def drop_ow_thickness(self, z1: Tensor, m: Tensor) -> Tensor:
        """Mask m without the SIT / HS pixels whose SIC target (normalised z1) is open water."""
        i_sic = Z_NAMES.index("SIC")
        sic = z1[:, i_sic] * self.nrm.z_std[:, i_sic] + self.nrm.z_mean[:, i_sic]
        ow = m[:, i_sic] & (sic <= D.OPEN_WATER_SIC)
        m = m.clone()
        for name in ("SIT", "HS"):
            m[:, Z_NAMES.index(name)] &= ~ow
        return m

    def inc_sc(self) -> Tensor | float:
        """Scale of the generated increment: inc_scale, inc_scale_sic for SIC."""
        sc = self.hparams.inc_scale or 1.0
        sic = self.hparams.get("inc_scale_sic")
        if sic is None:
            return sc
        out = torch.full_like(self.lo, sc)
        out[:, Z_NAMES.index("SIC")] = sic
        return out

    @torch.no_grad()
    def target(self, b: dict, keep: dict | None = None, z_in: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """(X^, S^, psi^) normalised, mask and scale floor; psi^ from the N0 EMA
        encoder on the full window of the day, where it saw observations.
        keep: the groups of the step's conditioning (weak_sic = "seen");
        z_in: the step's input state, physical (dense_increment)."""
        z, m, floor = self.n0.target_c(b)
        ws = self.hparams.get("weak_sic", True)
        sg = b["tgt_C_sigma"]
        no = torch.zeros_like(sg[:, 0], dtype=torch.bool)
        sic = sg[:, 0] == D.CIMR_TGT_SIGMA
        if not self.hparams.weak_targets or ws is False:
            drop_sic = sic
        elif ws == "seen" and keep is not None:  # only where the CIMR of the day is not in the conditioning
            drop_sic = sic & ~keep["h"].view(-1, 1, 1)
        else:
            drop_sic = no
        drop_sit = sg[:, 1] == D.CIMR_SIT_TGT_SIGMA if not self.hparams.weak_targets else no
        dense = self.hparams.get("dense_targets", False)
        if dense:  # the N0 analysis replaces the weak CIMR targets
            drop_sic, drop_sit = sic, sg[:, 1] == D.CIMR_SIT_TGT_SIGMA
        if drop_sic.any() or drop_sit.any():  # drop weak CIMR targets; keep the open-water zeros
            weak = torch.stack([drop_sic, drop_sit, no], 1)
            m = torch.cat([m[:, :N_X] & ~weak, m[:, N_X:]], 1)
        ctx = self.n0.encode(self.n0.ema.module, b)
        if dense:  # N1m: the N0 analysis of the day (mean of a few samples, all observations) wherever no strict target
            hp, n0 = self.hparams, self.n0
            kp = n0.keep_groups(z.shape[0], z.device, drop=False)
            seed = getattr(self, "_dense_seed", None) if hp.get("dense_paired", False) else None
            gens = [torch.Generator(z.device).manual_seed(seed + i) if seed is not None else None
                    for i in range(hp.dense_members)]
            a = torch.stack([n0.sample_c(n0.ema.module, ctx, b, kp, hp.dense_steps, gn) for gn in gens]).mean(0)
            an = self.nrm.z(a)
            prev = getattr(self, "_dense_prev", None)
            if hp.get("dense_increment", False) and z_in is not None and prev is not None:
                self._dense_prev = a
                tau = hp.get("dense_relax_days")
                r = 1.0 - math.exp(-1.0 / tau) if tau else 0.0
                an = self.nrm.z(z_in + (a - prev) + r * (prev - z_in))
                an = torch.minimum(torch.maximum(an, self.lo[:, :N_Z]), self.hi[:, :N_Z])
            fill = (b["omega_c"] > 0)[:, None] & ~m
            z = torch.where(fill, an, z)
            floor = torch.where(fill, torch.full_like(floor, hp.dense_sigma), floor)
            m = m | fill
        m_psi = ctx["m_C"][:, None].expand(-1, self.d_psi, -1, -1)
        return (torch.cat([z, ctx["psi"]], 1), torch.cat([m, m_psi], 1),
                torch.cat([floor, torch.zeros_like(ctx["psi"])], 1))

    def step_loss(self, b: dict, z: Tensor, psi: Tensor, keep: dict, noise=None, t=None) -> dict:
        hp = self.hparams
        z1, m, floor = self.target(b, keep, z)
        base = self.base(b, z, psi)
        cond, valid = self.cond(self.nets, b, z, psi, keep, base)
        lo, hi = self.lo, self.hi
        if hp.bg_sigma:  # background: no target -> previous (moved) state, floor bg_sigma
            bg = (b["omega_c"] > 0)[:, None] & ~m
            z1 = torch.where(bg, base, z1)
            floor = torch.where(bg, torch.full_like(floor, hp.bg_sigma), floor)
            m = m | bg
        if hp.get("ow_thickness", False):  # no thickness loss over open water (N1s)
            m = self.drop_ow_thickness(z1, m)
        if hp.increment:  # in units of inc_scale x the state scale
            sc = self.inc_sc()
            z1, lo, hi = torch.where(m, (z1 - base) / sc, 0.0), (lo - base) / sc, (hi - base) / sc
            floor = floor / sc
        per_ch, has, _, _ = self.nets.gen.loss(z1, m, cond, valid, floor, lo, hi, noise=noise, t=t,
                                                tobit=hp.get("tobit", False), margin=self.tobit_margin(),
                                                censor=self.tobit_censor())
        per_x = per_ch[:N_X]
        if hp.get("lambda_sic", 1.0) != 1.0:  # N1v: weight of the SIC NLL
            per_x = per_x * per_x.new_tensor([hp.lambda_sic] + [1.0] * (N_X - 1))
        out = {"X": channel_mean(per_x, has[:N_X]), "S": channel_mean(per_ch[N_X:N_Z], has[N_X:N_Z]),
               "psi": channel_mean(per_ch[N_Z:], has[N_Z:])}
        out["loss"] = out["X"] + self.hparams.lambda_s * out["S"] + self.hparams.lambda_psi * out["psi"]
        return out

    @torch.no_grad()
    def step(self, nets: N1Nets, b: dict, z: Tensor, psi: Tensor, keep: dict, n_steps: int,
             w: float = 1.0, generator=None, bounded: bool = True, temp: float = 1.0,
             temp_vars=None) -> tuple[Tensor, Tensor]:
        """One transition step (physical z, latent psi), with guidance weight w
        on the observations (w = 0: free simulation, w = 1: assimilation).
        bounded=False: sampler without the censoring of the one-step
        prediction (the caller clips afterwards, e.g. rollout's Pi_S).
        temp: sampling temperature, scale of the initial noise of the Z
        channels in temp_vars (None: all Z; psi keeps 1). Inference only
        (N1v: the member spread grows ~sqrt(k) in rollouts, and the bounds turn
        it into a drift of the mean: ice next to the edge, July pack loss)."""
        base = self.base(b, z, psi)
        cond, valid = self.cond(nets, b, z, psi, keep, base)
        cond_null = self.cond(nets, b, z, psi, {**keep, "h": torch.zeros_like(keep["h"])}, base)[0] if w != 1.0 else None
        lo, hi = self.lo, self.hi
        sc = self.inc_sc()
        if self.hparams.increment:
            lo, hi = (lo - base) / sc, (hi - base) / sc
        if not bounded:
            lo = hi = None
        zn = nets.gen.sample(cond, valid, n_steps, lo=lo, hi=hi, cond_null=cond_null, w=w, generator=generator,
                             temp=self.temp_scale(temp, temp_vars))
        if self.hparams.increment:
            zn = base + zn * sc
        z = self.nrm.z_inv(zn[:, :N_Z])
        if self.hparams.get("ow_thickness", False):
            z = zero_ow_thickness(z)
        return z, zn[:, N_Z:]

    @torch.no_grad()
    def analysis(self, b0: dict, n_steps: int, generator=None) -> tuple[Tensor, Tensor]:
        """Initial state at t: a sample of N0 (EMA) and psi = Psi_bar(h_C^t)."""
        n0 = self.n0
        ctx = n0.encode(n0.ema.module, b0)
        keep = n0.keep_groups(b0["omega_c"].shape[0], b0["omega_c"].device, drop=False)
        return n0.sample_c(n0.ema.module, ctx, b0, keep, n_steps, generator), ctx["psi"]

    # --------------------------------------------------------------- train

    def losses(self, days: list[dict], train: bool = True) -> dict:
        hp = self.hparams
        bsz, dev = days[0]["omega_c"].shape[0], days[0]["omega_c"].device
        gen = None
        if hp.get("dense_paired", False):  # one noise for the initial analysis and every dense target of the rollout
            self._dense_seed = int(torch.randint(0, 2 ** 31 - 1, ()).item())
            gen = torch.Generator(dev).manual_seed(self._dense_seed)
        z, psi = self.analysis(days[0], hp.analysis_steps or hp.push_steps, gen)
        self._dense_prev = z if hp.get("dense_increment", False) else None  # A_t: previous paired analysis
        total, out = 0.0, {}
        for k in range(1, self.k_now(len(days)) + 1):
            keep = self.keep(bsz, dev, train)
            lk = self.step_loss(days[k], z, psi, keep)
            total = total + hp.gamma ** (k - 1) * lk["loss"]
            if k == 1:  # comparable across epochs (the total grows with the curriculum K): checkpoint selection
                out["loss_k1"] = lk["loss"]
            out.update({f"{n}_k{k}": v for n, v in lk.items() if n != "loss"})
            if k < self.k_now(len(days)):
                z, psi = self.step(self.nets, days[k], z, psi, keep, hp.push_steps)
        out["loss"] = total
        if hp.bg_advect:
            out["drift_alpha"], out["drift_theta_deg"] = self.drift[0].exp().detach(), self.drift[1].detach() * 180 / math.pi
        return out

    def training_step(self, batch, batch_idx):
        out = self.losses(batch)
        self.log("k_now", float(self.k_now(len(batch))))
        if not torch.isfinite(out["loss"]):
            # one non-finite batch (an aberrant rollout state, an extreme censored term) poisons every
            # weight (the N1f run turned nan at epoch 21): skip it, count it
            self._skipped = getattr(self, "_skipped", 0) + 1
            self.log("train_skipped_steps", float(self._skipped))
            return None
        if self.hparams.get("finetune_n0", False):
            j = int(torch.randint(len(batch), ()))
            out["n0_loss"] = self.n0.losses(dict(batch[j]))["loss"]
            out["loss"] = out["loss"] + self.hparams.lambda_n0 * out["n0_loss"]
        self.log_dict({f"train_{k}": v for k, v in out.items()}, batch_size=batch[0]["omega_c"].shape[0])
        return out["loss"]

    def on_before_optimizer_step(self, optimizer):
        """Finite loss but non-finite gradients: skip the update as well."""
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.parameters()):
            optimizer.zero_grad(set_to_none=True)
            self._skipped = getattr(self, "_skipped", 0) + 1
            self.log("train_skipped_steps", float(self._skipped))

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.ema.update_parameters(self.nets)
        if self.hparams.get("finetune_n0", False):
            self.n0.ema.update_parameters(self.n0.nets)

    @torch.no_grad()
    def scores(self, days: list[dict]) -> dict:
        """Ensemble assimilation rollout (w = 1) from the N0 analysis: RMSE and
        fair CRPS of X_C on Y^tgt per lead."""
        from .rollout import rollout
        hp, out = self.hparams, {}
        ens = torch.stack([rollout(self, days, len(days) - 1, w=1.0, seed=s)[0] for s in range(hp.n_members)], 1)
        n = hp.n_members
        for k in range(1, len(days)):
            tgt, m = days[k]["tgt_C"], strict_mask(days[k])[:, :N_X]
            e = ens[:, :, k, :N_X]
            crps = (e - tgt[:, None]).abs().mean(1) - (e[:, :, None] - e[:, None]).abs().sum((1, 2)) / (2 * n * (n - 1))
            for c, name in enumerate(("SIC", "SIT", "HS")):
                if m[:, c].any():
                    out[f"rmse_{name}_k{k}"] = ((e.mean(1)[:, c] - tgt[:, c])[m[:, c]] ** 2).mean().sqrt()
                    out[f"crps_{name}_k{k}"] = crps[:, c][m[:, c]].mean()
        return out

    def _eval_step(self, batch, batch_idx, phase):
        bsz = batch[0]["omega_c"].shape[0]
        out = self.losses(batch, train=False)
        if self.hparams.get("finetune_n0", False):  # N0 must not degrade on its own targets
            out["n0_loss"] = self.n0.losses(dict(batch[0]), drop=False)["loss"]
        self.log_dict({f"{phase}_{k}": v for k, v in out.items()}, batch_size=bsz, sync_dist=True)
        if phase == "test" or (self.current_epoch % self.hparams.score_every == 0
                               and batch_idx < self.hparams.n_score_batches):
            self.log_dict({f"{phase}_{k}": v for k, v in self.scores(batch).items()}, batch_size=bsz, sync_dist=True)

    def validation_step(self, batch, batch_idx):
        self._eval_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx):
        self._eval_step(batch, batch_idx, "test")

    def configure_optimizers(self):
        params = [p for p in self.nets.parameters() if p.requires_grad]
        if self.hparams.bg_advect:
            params.append(self.drift)
        groups = [{"params": params}]
        if self.hparams.get("finetune_n0", False):
            groups.append({"params": [p for p in self.n0.nets.parameters() if p.requires_grad],
                           "lr": self.hparams.lr_n0})
        opt = torch.optim.Adam(groups, lr=self.hparams.lr, betas=tuple(self.hparams.betas))
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=self.hparams.lr_scheduler_start_factor,
                                                  total_iters=self.hparams.lr_scheduler_iters)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 1}}
