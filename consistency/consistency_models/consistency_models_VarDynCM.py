import os
from typing import NamedTuple, Optional, Tuple
import torch.nn.functional as F
from .utils import *

# VarDynCM — Variational Dynamical Consistency Model
#
# Fusion of VarCM (pairwise self-consistency, no prescribed forward SDE)
# and DynCM (spinup / physical time structure with Karras parametrisation).
#
# TIME AXIS  (same as DynCM v6):
#   Diffusion time t ∈ [0, 1]:  t > sb = spin-up (noise),  t ≤ sb = physical
#   Solver progress s = 1 - t:  s=0 (noise) → s=1 (clean)
#
# KEY DIFFERENCES from DynCM:
#   Spin-up  : x_start = τ·σ_max·ε + (1-τ)·IC   where τ(t)=(t-sb)/(1-sb)
#              Derived from the boundary-relative c_skip (self-consistent,
#              NOT an SDE assumption).  At t=1: pure noise.  At t=sb: clean IC.
#   Physical : x_start = x_k               (GT frame directly, NO interpolation)
#
# VARIATIONAL GRADIENT CONDITIONING:
#   conditioning_mode = "none" : no extra gradient (same as DynCM)
#   conditioning_mode = "grad" : ∇_x J(x, y) passed to model as separate signal
#     — GATED BY PHYSICAL TIME:
#       spin-up (t > sb)  : grad_cond = 0  (noise has no physical meaning)
#       physical (t ≤ sb) : grad_cond = ∇_x J(x_k, y) / std(∇J)
#
#   J(x, y, t) = J_o(x, y, t) + λ_reg · J_b(x)
#   J_o = Σ_k w_k(t) · ||x - y_k||²_{mask_k}   (temporally-weighted obs cost)
#   J_b = ||x - Phi(x)||²                        (prior / AE regularisation)
#
# LOSS:
#   L = L_comp + λ_IC · L_IC + λ_phys · L_phys + λ_obs · L_obs + λ_ae · L_ae
#
#   L_ae = MSE(Φ(x_frame), x_frame)  — trains prior_cost directly.
#   prior_cost parameters receive zero gradient from the other terms (autograd
#   is taken w.r.t. a detached x_leaf only), so this explicit term is required.
#
# Pairwise preconditioner (regime-dependent, NO SDE / NO interpolant assumption):
#   Spin-up  (t > sb): c_skip = (t'-sb)/(t-sb), c_out = (t-t')/(t-sb)
#     Telescopes: ∏(t'_k - sb)/(t_k - sb) = 0  → noise fully eliminated at t=sb
#   Physical (t ≤ sb): c_skip = t'/t,  c_out = 1 - t'/t
#   output = c_skip · x  +  c_out · F_θ(x, y, t, t'; grad_cond)
#
# v8 fix: Student takes the BIGGER step (current → next), teacher takes
# the SMALLER step (intermediate → next). Matches CM pairwise design.


# ── Types ─────────────────────────────────────────────────────────────────────

class VarDynCMOutput(NamedTuple):
    loss:          Tensor
    loss_comp:     Tensor
    loss_IC:       Tensor
    loss_phys:     Tensor
    loss_obs:      Tensor   # MSE at observed pixels only — breaks smoothness
    loss_ae:       Tensor   # AE reconstruction — trains prior_cost
    num_timesteps: int
    times:         Tensor


# ── Variational cost modules ──────────────────────────────────────────────────

class VarDynCMObsCost(nn.Module):
    """
    Physical-time observation cost for VarDynCM.

    x : (B, 1, H, W)  current physical state (single frame at time t)
    y : (B, C, H, W)  full observation window (NaN = unobserved)
    t : (B,)          diffusion time in physical regime (t ≤ spinup_boundary)

    J_o(x, y, t) = Σ_k w_k(t) · ||x − y_k||²_{mask_k}

    w_k(t) mirrors _compute_obs_weights: w points to the observation frame(s)
    nearest to the physical time t.  This makes J_o consistent with the
    temporal structure used by the UNet's w_obs input channel.
    """

    def __init__(self, sigma_obs: float = 1.0, spinup_boundary: float = 0.7):
        super().__init__()
        self.sigma_obs        = sigma_obs
        self.spinup_boundary  = spinup_boundary

    def forward(self, x: Tensor, y: Tensor, t: Tensor) -> Tensor:
        B, C, H, W = y.shape
        sb   = self.spinup_boundary
        dev, dtype = y.device, x.dtype

        mask   = (~torch.isnan(y)).to(dtype=dtype)
        y_fill = torch.nan_to_num(y, nan=0.0)

        # Temporal weights — same schedule as _make_regime_input
        phys_step = sb / max(C - 1, 1)
        phys_steps = torch.linspace(0.0, sb, C, device=dev, dtype=dtype)
        t_c  = t.clamp(0.0, sb).unsqueeze(1)
        idx  = torch.searchsorted(
            phys_steps.unsqueeze(0).expand(B, -1).contiguous(), t_c
        ).squeeze(1).clamp(1, C - 1)
        b_idx = torch.arange(B, device=dev)
        a    = ((phys_steps[idx] - t.clamp(0., sb)) / phys_step).clamp(0., 1.)
        w    = torch.zeros(B, C, device=dev, dtype=dtype)
        w[b_idx, C - idx]     = a
        w[b_idx, C - 1 - idx] = 1.0 - a       # (B, C)

        cost = x.new_zeros(B)
        for k in range(C):
            wk   = w[:, k].view(B, 1, 1, 1)
            mk   = mask[:, [k], :, :]
            diff = mk * (x - y_fill[:, [k], :, :])
            cost = cost + wk * diff.pow(2).sum(dim=(-1, -2, -3))

        n_obs = mask.sum(dim=(-1, -2, -3)).clamp(min=1.0)
        return (cost / n_obs / (2.0 * self.sigma_obs ** 2)).mean()


class VarDynCMPriorCost(nn.Module):
    """
    Prior cost for single-frame VarDynCM: J_b(x) = ||x − Φ(x)||²

    Φ is a lightweight bilinear autoencoder (1-channel in, 1-channel out).
    """

    def __init__(self, dim_ae: int = 32):
        super().__init__()
        self.enc       = nn.Sequential(
            nn.Conv2d(1, dim_ae, 3, padding=1), nn.SiLU(),
            nn.Conv2d(dim_ae, dim_ae, 3, padding=1), nn.SiLU(),
        )
        self.dec_lin   = nn.Sequential(
            nn.Conv2d(dim_ae, dim_ae, 3, padding=1), nn.SiLU(),
            nn.Conv2d(dim_ae, 1, 3, padding=1),
        )
        self.dec_quad  = nn.Sequential(
            nn.Conv2d(dim_ae, dim_ae, 3, padding=1), nn.SiLU(),
            nn.Conv2d(dim_ae, 1, 3, padding=1),
        )

    def forward_ae(self, x: Tensor) -> Tensor:
        z = self.enc(x)
        return self.dec_lin(z) + self.dec_quad(z) ** 2

    def forward(self, x: Tensor) -> Tensor:
        return F.mse_loss(x, self.forward_ae(x)) * x.numel()


# ── Local observation conditioning helper ────────────────────────────────────

def _get_local_obs(y: Tensor, t: Tensor, spinup_boundary: float) -> Tensor:
    """
    Build (B, 2, H, W) = cat(y_local_filled, mask_local) for conditioning modes
    "obs" and "obs+grad".

    The "local" frame is the nearest physical anchor frame to diffusion time t,
    using the same frame↔time mapping as _make_regime_input:
        physical_steps[k] = sb * k / (C-1)  →  frame index C-1-k

    Returns zeros for spin-up elements (t > spinup_boundary).
    """
    B, C, H, W = y.shape
    device, dtype = y.device, t.dtype

    phys_steps = torch.linspace(0.0, spinup_boundary, C, device=device, dtype=dtype)
    t_c  = t.clamp(0.0, spinup_boundary)
    # argmin distance to physical anchor grid → physical-step index k
    k_idx = (phys_steps.unsqueeze(0) - t_c.unsqueeze(1)).abs().argmin(dim=1)  # (B,)
    frame_idx = (C - 1 - k_idx).clamp(0, C - 1)                               # frame in y

    y_fill = torch.nan_to_num(y, nan=0.0).to(dtype=dtype)
    mask   = (~torch.isnan(y)).to(dtype=dtype)

    b_idx   = torch.arange(B, device=device)
    y_local = y_fill[b_idx, frame_idx].unsqueeze(1)   # (B, 1, H, W)
    m_local = mask  [b_idx, frame_idx].unsqueeze(1)   # (B, 1, H, W)

    # Zero out spin-up elements (no physical meaning)
    is_spinup = (t > spinup_boundary).view(B, 1, 1, 1)
    y_local = y_local * (~is_spinup)
    m_local = m_local * (~is_spinup)

    return torch.cat([y_local, m_local], dim=1)        # (B, 2, H, W)


# ── Physical-time gradient of variational cost ────────────────────────────────


def _gauss_blur(g, sigma):
    """Separable Gaussian smoothing over the last two dims, reflect padding (rebuttal)."""
    r = max(1, int(3 * sigma))
    k = torch.arange(-r, r + 1, device=g.device, dtype=g.dtype)
    k = torch.exp(-0.5 * (k / sigma) ** 2); k = k / k.sum()
    sh = g.shape
    z = g.reshape(-1, 1, sh[-2], sh[-1])
    z = torch.nn.functional.conv2d(torch.nn.functional.pad(z, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    z = torch.nn.functional.conv2d(torch.nn.functional.pad(z, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return z.reshape(sh)

def _compute_physical_grad_J(
    x:               Tensor,             # (B, 1, H, W)  physical state
    y:               Tensor,             # (B, C, H, W)  observations
    t:               Tensor,             # (B,)          physical diffusion time
    obs_cost:        nn.Module,
    prior_cost:      Optional[nn.Module],
    lambda_reg:      Optional[nn.Parameter],
    spinup_boundary: float,
) -> Tensor:
    """
    Compute ∇_x J(x, y, t) for elements in the physical regime (t ≤ spinup_boundary).

    J = J_o(x, y, t) + λ_reg · J_b(x)

    Returns the normalised gradient (unit std), shape (B, 1, H, W).
    Only meaningful when called with t ≤ spinup_boundary.
    """
    # Two independent leaf tensors → two independent graphs → no retain_graph needed.
    # Normalise each term independently so neither J_o nor J_b dominates.
    xl_Jo = x.detach().float().requires_grad_(True)
    xl_Jb = x.detach().float().requires_grad_(True)
    y_f   = y.detach().float()
    t_f   = t.detach().float()

    try:
        cost_dtype = next(obs_cost.parameters()).dtype
    except StopIteration:
        cost_dtype = torch.float32

    # Snap t to the nearest physical anchor grid point so that the obs-cost
    # temporal weight is exactly 1 on one frame.  x is always the nearest GT
    # frame to t (from _get_start), so the gradient must compare against that
    # same frame's observation only — using interpolated weights mixes two
    # different frames and breaks temporal coherence.
    C_y = getattr(obs_cost, "n_frames", None) or y.shape[1]   # (rebuttal, SIC) y may carry extra channels
    phys_grid = torch.linspace(0.0, spinup_boundary, C_y, device=xl_Jo.device, dtype=torch.float32)
    t_snap = phys_grid[
        (phys_grid.unsqueeze(0) - t_f.clamp(0.0, float(spinup_boundary)).unsqueeze(1))
        .abs().argmin(dim=1)
    ]  # (B,) — each t rounded to nearest physical frame time

    # VARDYNCM_GRAD_TARGET=future: gradient of the misfit to the NEXT frame's observations (the information the
    # transition x_k -> x_{k+1} needs: Doob h-transform direction grad log p(y_{k+1} | .), evaluated at x_k), without
    # the prior term. Default ("current"): misfit to the current frame + prior (submitted VarDynCM).
    future = os.environ.get("VARDYNCM_GRAD_TARGET", "current") == "future"
    # VARDYNCM_GRAD_LAST=current (ICML, SIC): the last frame, which has no next frame, receives the gradient of the
    # misfit to its own observations instead of a null gradient
    last_current = future and os.environ.get("VARDYNCM_GRAD_LAST", "zero") == "current"
    if future:
        step = float(spinup_boundary) / max(C_y - 1, 1)
        has_next = (t_snap - step) > -1e-6
        t_snap = torch.where(has_next, t_snap - step, t_snap) if last_current else (t_snap - step).clamp(min=0.0)
    with torch.enable_grad():
        Jo   = obs_cost(xl_Jo.to(cost_dtype), y_f.to(cost_dtype), t_snap.to(cost_dtype))
        g_Jo = torch.autograd.grad(Jo.float(), xl_Jo, create_graph=False, allow_unused=True)[0]
        if prior_cost is not None:
            Jb   = prior_cost(xl_Jb.to(cost_dtype))
            g_Jb = torch.autograd.grad(Jb.float(), xl_Jb, create_graph=False, allow_unused=True)[0]
        else:
            g_Jb = None

    if g_Jo is None:
        g_Jo = torch.zeros_like(x)
    if g_Jb is None:
        g_Jb = torch.zeros_like(x)

    g_Jo = g_Jo.detach()
    g_Jb = g_Jb.detach()
    if future:
        if not last_current:
            g_Jo = g_Jo * has_next.view(-1, 1, 1, 1).to(g_Jo.dtype)
        return (g_Jo / g_Jo.std().clamp(min=1e-8)).to(dtype=x.dtype)
    _sig = float(os.environ.get("VARDYNCM_GRAD_SMOOTH", "0") or 0)
    if _sig > 0:   # (rebuttal) B^{1/2}-like preconditioning: Gaussian smoothing of the (track-supported) obs gradient
        g_Jo = _gauss_blur(g_Jo.float(), _sig).to(g_Jo.dtype)
    return (
        g_Jo / g_Jo.std().clamp(min=1e-8)
        + g_Jb / g_Jb.std().clamp(min=1e-8)
    ).to(dtype=x.dtype)


# ── h-transform kernel (constraint of the physical jumps) ─────────────────────
class HKernel(nn.Module):
    """Symmetric positive semi-definite convolution K = W^T W (learned model-error covariance Q, up to dt):
    the gradient input G must change the physical jump by -K G (Doob h-transform / optimal nudging,
    g(x, G) - g(x, 0) = -dt Q grad log h to first order)."""
    def __init__(self, size: int = 15):
        super().__init__()
        r = torch.arange(size) - size // 2
        w = torch.exp(-(r[None] ** 2 + r[:, None] ** 2) / (2 * (size / 6) ** 2))
        self.w = nn.Parameter((0.1 * w / w.sum()).view(1, 1, size, size))
        self.pad = size // 2

    def forward(self, G: Tensor) -> Tensor:
        w = self.w.to(G.dtype)
        return F.conv_transpose2d(F.conv2d(G, w, padding=self.pad), w, padding=self.pad)


# ── Forward wrapper with variational gradient conditioning ────────────────────

def _fwd(
    model:            nn.Module,
    x:                Tensor,
    y:                Tensor,
    t:                Tensor,
    t_prime:          Tensor,
    spinup_boundary:  float,
    # variational conditioning (optional)
    obs_cost:         Optional[nn.Module]    = None,
    prior_cost:       Optional[nn.Module]    = None,
    lambda_reg:       Optional[nn.Parameter] = None,
    conditioning_mode: str                   = "none",
    grad_scale:       Optional[Tensor]       = None,   # (B,) multiplies the gradient input (0: jump without it)
    return_grad:      bool                   = False,
    **kw,
) -> Tensor:
    """
    VarDynCM single-step forward pass with regime-dependent pairwise
    preconditioning (no SDE / no interpolant assumption):

      Spin-up  (t > sb): c_skip = (t'-sb)/(t-sb)      (boundary-relative)
      Physical (t ≤ sb): c_skip = t'/t                 (self-consistent)

    The spin-up formula telescopes: ∏(t'_k-sb)/(t_k-sb) → 0 at t=sb,
    guaranteeing full noise elimination at the boundary regardless of
    the number of sampling steps.

      conditioning_mode:
        "none"     — no extra conditioning                            (grad_j_channels=0)
        "grad"     — ∇J(x,y,t)/std  in physical regime               (grad_j_channels=1)
        "obs"      — cat(y_local, mask_local)  in physical regime     (grad_j_channels=2)
        "obs+grad" — cat(y_local, mask_local, ∇J)  in physical regime (grad_j_channels=3)
    """
    grad_cond: Optional[Tensor] = None

    if conditioning_mode in ("grad", "obs", "obs+grad"):
        B = x.shape[0]
        n_ch = {"grad": 1, "obs": 2, "obs+grad": 3}[conditioning_mode]
        grad_cond = torch.zeros(B, n_ch, *x.shape[2:], device=x.device, dtype=x.dtype)

        is_phys = (t <= spinup_boundary)
        if is_phys.any():
            b_p = torch.where(is_phys)[0]

            if conditioning_mode in ("obs", "obs+grad"):
                loc = _get_local_obs(y[b_p], t[b_p], spinup_boundary)  # (B_p, 2, H, W)
                grad_cond[b_p, :2] = loc

            if conditioning_mode in ("grad", "obs+grad") and obs_cost is not None:
                g_J = _compute_physical_grad_J(
                    x[b_p], y[b_p], t[b_p],
                    obs_cost, prior_cost, lambda_reg, spinup_boundary,
                )
                ch = 2 if conditioning_mode == "obs+grad" else 0
                grad_cond[b_p, ch:ch + 1] = g_J

    sb = spinup_boundary
    is_spinup = (t > sb)
    is_sp = pad_dims_like(is_spinup.to(x.dtype), x)

    # Spin-up: boundary-relative (no SDE assumption, telescopes to 0 at t=sb)
    c_skip_sp = pad_dims_like(
        (t_prime - sb).clamp(min=0) / (t - sb).clamp(min=1e-8), x
    )
    c_out_sp  = 1.0 - c_skip_sp

    # Physical: self-consistent (t'/t)
    c_skip_ph = pad_dims_like(t_prime / t.clamp(min=1e-8), x)
    c_out_ph  = 1.0 - c_skip_ph

    c_skip = is_sp * c_skip_sp + (1 - is_sp) * c_skip_ph
    c_out  = is_sp * c_out_sp  + (1 - is_sp) * c_out_ph

    if grad_scale is not None and grad_cond is not None:
        grad_cond = grad_cond * grad_scale.view(-1, 1, 1, 1).to(grad_cond.dtype)
    model_out = model(x, y, t, t_prime, grad_cond=grad_cond, **kw)
    out = c_skip * x + c_out * model_out
    return (out, grad_cond) if return_grad else out


# ── Training ──────────────────────────────────────────────────────────────────

class VarDynCMTraining:
    """
    Pairwise self-consistency training for VarDynCM.

    Parameters
    ----------
    conditioning_mode : "none" | "grad"
        "none" — no gradient conditioning (same as DynCM)
        "grad" — ∇J passed to model in physical regime, zeros in spin-up
    obs_cost / prior_cost / lambda_reg_init
        Required when conditioning_mode = "grad".
        lambda_reg is a learnable scalar weight; pass the nn.Parameter from the
        Lightning module so that it is optimised jointly.
    """

    def __init__(
        self,
        spinup_boundary:    float = 0.7,
        sigma_max:          float = 3.0,
        initial_timesteps:  int   = 5,
        final_timesteps:    int   = 50,
        lambda_IC:          float = 1.0,
        lambda_phys:        float = 1.0,
        lambda_obs:         float = 0.0,
        lambda_ae:          float = 1.0,
        conditioning_mode:  str   = "none",
    ):
        self.spinup_boundary   = spinup_boundary
        self.sigma_max         = sigma_max
        self.initial_timesteps = initial_timesteps
        self.final_timesteps   = final_timesteps
        self.lambda_IC         = lambda_IC
        self.lambda_phys       = lambda_phys
        self.lambda_obs        = lambda_obs
        self.lambda_ae         = lambda_ae
        self.conditioning_mode = conditioning_mode

    def __call__(
        self,
        student:    nn.Module,
        teacher:    nn.Module,
        x:          Tensor,               # (B, C, H, W)  GT physical frames
        y:          Tensor,               # (B, C, H, W)  observations (NaN = unobs.)
        current_step:  int,
        total_steps:   int,
        obs_cost:      Optional[nn.Module]    = None,
        prior_cost:    Optional[nn.Module]    = None,
        lambda_reg:    Optional[nn.Parameter] = None,
        **kwargs,
    ) -> VarDynCMOutput:

        B, C, H, W = x.shape
        sb  = self.spinup_boundary
        dev = x.device

        # Clamp to final_timesteps: timesteps_schedule() has no built-in ceiling
        # and keeps growing unbounded once current_step exceeds total_steps
        # (see consistency_models_CM.py fix -- same class of bug).
        N = max(min(timesteps_schedule(
            current_step, total_steps,
            self.initial_timesteps, self.final_timesteps), self.final_timesteps), 3)
        times = torch.linspace(1.0, 1e-8, N, device=dev)

        # ── Spinup / physical partition ───────────────────────────────────────
        k_IC         = int((times > sb).sum().item()) - 1
        valid_spinup = list(range(0, max(0, k_IC - 1)))
        valid_phys   = list(range(k_IC + 1, N - 2))
        valid_all    = valid_spinup + valid_phys or list(range(N - 2))

        vt       = torch.tensor(valid_all, device=dev)
        rand_pos = torch.randint(0, len(valid_all), (B,), device=dev)
        tidx     = vt[rand_pos]

        t_curr = times[tidx]      # t_i  (largest)
        t_int  = times[tidx + 1]  # t_j  (middle)
        t_next = times[tidx + 2]  # t_k  (smallest)

        IC    = x[:, [0], :, :]
        noise = torch.randn(B, 1, H, W, device=dev, dtype=x.dtype)
        x_start = _get_start(x, noise, t_curr, sb, self.sigma_max)

        def fwd(m, inp, tc, tn):
            return _fwd(
                m, inp, y, tc, tn, sb,
                obs_cost=obs_cost, prior_cost=prior_cost, lambda_reg=lambda_reg,
                conditioning_mode=self.conditioning_mode,
                **kwargs,
            )

        # ── L_comp: pairwise consistency (v8 fix: student=big step, teacher=small step)
        student_pred = fwd(student, x_start, t_curr, t_next)

        with torch.no_grad():
            x_int_gt     = _get_start(x, noise, t_int,  sb, self.sigma_max)
            x_next_gt    = _get_start(x, noise, t_next, sb, self.sigma_max)
            teacher_pred = fwd(teacher, x_int_gt, t_int, t_next)
            is_phys      = (t_curr <= sb).view(B, 1, 1, 1)
            target_comp  = torch.where(is_phys, x_next_gt.to(student_pred.dtype), teacher_pred)

        loss_comp = pseudo_huber_loss(student_pred, target_comp.detach()).mean()

        # ── L_IC: spin-up anchoring  g(noise, t_spin, t_IC=sb) = IC ─────────
        if k_IC >= 1:
            t_sp_pool = times[:k_IC + 1]
            sp_idx    = torch.randint(0, k_IC + 1, (B,), device=dev)
            t_sp      = t_sp_pool[sp_idx]
            t_IC_vec  = torch.full((B,), sb, device=dev, dtype=x.dtype)
            noise_sp  = torch.randn(B, 1, H, W, device=dev, dtype=x.dtype)
            x_sp      = _get_start(x, noise_sp, t_sp, sb, self.sigma_max)
            pred_IC   = _fwd(
                student, x_sp, y, t_sp, t_IC_vec, sb,
                conditioning_mode="none",
                **kwargs,
            )
            loss_IC   = pseudo_huber_loss(pred_IC, IC).mean()
        else:
            loss_IC = x.new_zeros(())

        # ── L_phys: physical anchoring  g(x_k, t_k, t_{k+1}) = x_{k+1} ──────
        # ── L_obs:  same but MSE restricted to observed pixels of x_{k+1} ───
        loss_phys = x.new_zeros(())
        loss_obs  = x.new_zeros(())
        for k in range(C - 1):
            t_k   = sb * (C - 1 - k) / max(C - 1, 1)
            t_k1  = sb * (C - 2 - k) / max(C - 1, 1)
            x_k   = x[:, [k],     :, :]
            x_k1  = x[:, [k + 1], :, :]
            t_k_v  = torch.full((B,), t_k,  device=dev, dtype=x.dtype)
            t_k1_v = torch.full((B,), t_k1, device=dev, dtype=x.dtype)
            pred   = fwd(student, x_k, t_k_v, t_k1_v)
            loss_phys = loss_phys + pseudo_huber_loss(pred, x_k1).mean()

            mask_k1 = (~torch.isnan(y[:, [k + 1], :, :])).to(dtype=x.dtype)
            n_obs   = mask_k1.sum().clamp(min=1.0)
            loss_obs = loss_obs + (pseudo_huber_loss(pred, x_k1) * mask_k1).sum() / n_obs

        loss_phys = loss_phys / max(C - 1, 1)
        loss_obs  = loss_obs  / max(C - 1, 1)

        # ── L_ae: AE reconstruction — trains prior_cost directly ─────────────
        # prior_cost.parameters() receive zero gradient from all other terms
        # (autograd is taken w.r.t. a detached x_leaf only).  This explicit
        # reconstruction term is required for prior_cost to learn a meaningful
        # state manifold; without it the gradient ∇J_b stays random, causing
        # grad_j_projection to amplify noise → variance explosion.
        if prior_cost is not None and self.lambda_ae > 0.0:
            x_flat = x.reshape(B * C, 1, H, W)
            ae_dtype = next(prior_cost.parameters()).dtype
            l_ae = F.mse_loss(
                prior_cost.forward_ae(x_flat.to(dtype=ae_dtype, non_blocking=True)),
                x_flat.to(dtype=ae_dtype, non_blocking=True),
            ).float()
        else:
            l_ae = x.new_zeros(())

        loss = (loss_comp
                + self.lambda_IC   * loss_IC
                + self.lambda_phys * loss_phys
                + self.lambda_obs  * loss_obs
                + self.lambda_ae   * l_ae)
        return VarDynCMOutput(loss, loss_comp, loss_IC, loss_phys, loss_obs, l_ae, N, times)


def variogram_score(ens: Tensor, x0: Tensor, M: int, lags=(1, 2, 4, 8, 16), p: float = 0.5) -> Tensor:
    """Variogram score of order p over pixel pairs at the given lags along both spatial axes:
    mean over pairs of (|x0_i - x0_j|^p - mean_m |X^m_i - X^m_j|^p)^2, pairs with a missing target skipped.
    Proper; sensitive to the spatial roughness of the members, which the marginal CRPS terms barely constrain.
    ens, x0: (B*M, C, H, W) in repeat_interleave layout. Returns a scalar."""
    from .consistency_models_VarCM import _shift_diff
    valid = torch.isfinite(x0)[::M]
    x0c = torch.nan_to_num(x0)[::M]
    pw = lambda d: (d * d + 1e-6) ** (p / 2)
    terms = []
    for h in lags:
        for d in (ens.dim() - 1, ens.dim() - 2):
            if ens.shape[d] <= h:
                continue
            v = (valid.narrow(d, h, ens.shape[d] - h) & valid.narrow(d, 0, ens.shape[d] - h)).to(ens.dtype)
            de = pw(_shift_diff(ens, d, h))
            de = de.reshape(-1, M, *de.shape[1:]).mean(1)
            dy = pw(_shift_diff(x0c, d, h))
            terms.append((((dy - de) ** 2) * v).sum() / v.sum().clamp(min=1.0))
    return torch.stack(terms).mean() if terms else ens.new_zeros(())


class VarDynCMCRPSTraining(VarDynCMTraining):
    """Teacher-free, trajectory-free posterior sampler for VarDynCM (ICLR rebuttal).

    The submitted objective anchors every jump on the ground truth with an L2 loss (L_comp in the physical
    regime, L_IC, L_phys, L_obs): its optimum is the conditional mean of each frame, so samples have no spread.
    Here the data enter only through a proper score of an ensemble of rollouts:

      * rollout (few-step, exactly the sampler's frame grid): M draws z per (x, y);
            x^(IC) = g(sigma_max z; 1 -> sb),  x^(k+1) = g(x^(k); t_k -> t_{k+1}),  k = 0..C-2
      * L_traj = CRPS loss of the M trajectories against x (pixel values + spatial increments at several lags
        + temporal increments), see consistency_models_VarCM.crps_field_loss;
      * L_semi = pure self-consistency of each jump along the rollout (no data): g(u; t_a -> t_b) must match
        g_ema(g_ema(u; t_a -> t_mid); t_mid -> t_b), t_mid uniform in (t_b, t_a), u the (detached) rollout state.
        This keeps the operator consistent for finer sampling grids (any NFE);
      * L_ae unchanged (trains the prior cost of J).
    The fields of VarDynCMOutput are reused: loss_comp = L_semi, loss_phys = L_traj, loss_obs = CRPS on
    observed pixels, loss_IC = 0.
    """

    def __init__(self, crps_members: int = 8, crps_lags=(1, 2, 4, 8), crps_w_inc: float = 1.0,
                 lambda_semi: float = 1.0, lambda_traj: float = 1.0, w_ic: float = 0.0,
                 grid_refine: tuple = (), augment: bool = False,
                 lambda_h: float = 0.0, grad_drop: float = 0.0, lambda_sp_tw: float = 0.0, sp_tw_taumax: float = 0.2,
                 lambda_vs: float = 0.0, vs_lags=(1, 2, 4, 8, 16), vs_p: float = 0.5,
                 **kw):
        super().__init__(**kw)
        # lambda_vs   : variogram score (Scheuerer & Hamill 2015) of the rollout ensemble at the spatial lags vs_lags,
        #               order vs_p: matches the ensemble roughness (structure function) to the target's, member by member
        self.lambda_vs, self.vs_lags, self.vs_p = lambda_vs, tuple(vs_lags), vs_p
        # lambda_h    : h-transform constraint of the physical jumps, | g(x, G) - g(x, 0) + K G |^2 with K = W^T W
        #               learned (obs_cost.hkernel); needs a gradient input (conditioning_mode grad / obs+grad)
        # grad_drop   : probability of a null gradient input during the rollout (g(x, 0) stays a prior transition)
        # lambda_sp_tw: low-noise consistency of the spin-up: the jump to the initial condition from
        #               tau sigma_max z + (1-tau) IC, tau <= sp_tw_taumax, regresses on IC (Tweedie denoiser)
        self.lambda_h, self.grad_drop = lambda_h, grad_drop
        self.lambda_sp_tw, self.sp_tw_taumax = lambda_sp_tw, sp_tw_taumax
        self.crps_members, self.crps_lags, self.crps_w_inc = crps_members, crps_lags, crps_w_inc
        self.lambda_semi, self.lambda_traj = lambda_semi, lambda_traj
        # (rebuttal) extra weight on the CRPS of the first frame (initial condition): frame by frame, the spread
        # is smallest there (SSR 0.20 at the IC vs 0.63 at the last frame for VarDynCM_ls01b).
        self.w_ic = w_ic
        # (rebuttal) grid_refine=(1, 2, 3, 4): each segment of the frame grid (1 -> sb, then frame to frame) is
        # split into K jumps at random sorted times, K drawn from this set at every step, so that the frames are
        # scored for many sampling grids, not only the frame grid. With K > 1 only the last jump of each segment
        # carries a gradient and the state is detached between segments (memory). Empty: the frame grid only.
        self.grid_refine = tuple(grid_refine)
        self.augment = augment                    # random D4 transform of (x, y) at training time (SSH)

    def __call__(self, student, teacher, x, y, current_step, total_steps,
                 obs_cost=None, prior_cost=None, lambda_reg=None, **kwargs) -> VarDynCMOutput:
        from .consistency_models_VarCM import crps_field_loss, fair_crps, dihedral_augment
        M = self.crps_members
        if self.augment and student.training:
            x, y = dihedral_augment(x, y)
        B0, C, H, W = x.shape
        xr, yr = x.repeat_interleave(M, 0), y.repeat_interleave(M, 0)
        B, sb, dev = B0 * M, self.spinup_boundary, x.device
        frame_t = [sb * (C - 1 - k) / max(C - 1, 1) for k in range(C)]
        frame_t[-1] = max(frame_t[-1], 1e-8)
        tvec = lambda v: torch.full((B,), float(v), device=dev, dtype=x.dtype)

        gs = None
        if self.grad_drop > 0 and student.training:
            gs = (torch.rand(B, device=dev) >= self.grad_drop).to(x.dtype)

        def fwd(m, inp, tc, tn, scale=None, **extra):
            return _fwd(m, inp, yr, tvec(tc), tvec(tn), sb, obs_cost=obs_cost, prior_cost=prior_cost,
                        lambda_reg=lambda_reg, conditioning_mode=self.conditioning_mode,
                        grad_scale=gs if scale is None else scale, **extra, **kwargs)

        def semi(u, ta, tb, pred):
            tm = tb + (ta - tb) * float(torch.rand(()))
            with torch.no_grad():
                tgt = fwd(teacher, fwd(teacher, u.detach(), ta, tm), tm, tb)
            return pseudo_huber_loss(pred, tgt.to(pred.dtype)).mean()

        z = torch.randn(B, 1, H, W, device=dev, dtype=x.dtype)
        u = z * self.sigma_max
        K = int(self.grid_refine[torch.randint(len(self.grid_refine), (1,)).item()]) if self.grid_refine else 1
        if K == 1:
            cur = fwd(student, u, 1.0, frame_t[0])
            l_semi = semi(u, 1.0, frame_t[0], cur)
            frames = [cur]
            for k in range(C - 1):
                nxt = fwd(student, cur, frame_t[k], frame_t[k + 1])
                l_semi = l_semi + semi(cur, frame_t[k], frame_t[k + 1], nxt)
                frames.append(nxt)
                cur = nxt
            l_semi = l_semi / C
        else:
            def segment(state, ta, tb):
                # the first K-1 jumps without gradient (memory: same graph size as the frame grid); the last jump,
                # from a random intermediate time to the frame time, is scored by the CRPS and the semigroup term
                inner = sorted((ta - (ta - tb) * torch.rand(K - 1)).tolist(), reverse=True)
                ts = [ta] + inner
                with torch.no_grad():
                    for a, b in zip(ts[:-1], ts[1:]):
                        state = fwd(student, state, a, b)
                nxt = fwd(student, state.detach(), ts[-1], tb)
                return nxt, semi(state, ts[-1], tb, nxt)
            cur, l_semi = segment(u, 1.0, frame_t[0])
            frames = [cur]
            for k in range(C - 1):
                cur, ls = segment(cur.detach(), frame_t[k], frame_t[k + 1])
                l_semi = l_semi + ls
                frames.append(cur)
            l_semi = l_semi / C
        traj = torch.cat(frames, dim=1)                                   # (B, C, H, W)
        l_traj = crps_field_loss(traj, xr, M, self.crps_lags, self.crps_w_inc, time_dim=1)
        if self.w_ic > 0:
            l_traj = l_traj + self.w_ic * crps_field_loss(traj[:, :1], xr[:, :1], M, self.crps_lags,
                                                          self.crps_w_inc, time_dim=None)

        # y may carry extra channels after the C frames (SIC: cat(sar, osisaf)); targets may have gaps (SIC)
        mask = (~torch.isnan(yr[:, :C]) & torch.isfinite(xr)).to(traj.dtype)[::M]
        l_obs = (fair_crps(traj, torch.nan_to_num(xr), M) * mask).sum() / mask.sum().clamp(min=1.0)

        if prior_cost is not None and self.lambda_ae > 0.0:
            x_flat = x.reshape(B0 * C, 1, H, W)
            ae_dtype = next(prior_cost.parameters()).dtype
            v_ae = torch.isfinite(x_flat)
            x_flat = torch.nan_to_num(x_flat).to(ae_dtype)
            l_ae = ((prior_cost.forward_ae(x_flat) - x_flat).pow(2) * v_ae).sum().float() / v_ae.sum().clamp(min=1)
        else:
            l_ae = x.new_zeros(())

        l_extra = x.new_zeros(())
        if self.lambda_vs > 0:
            l_extra = l_extra + self.lambda_vs * variogram_score(traj, xr, M, self.vs_lags, self.vs_p)
        if self.lambda_h > 0:
            hk = getattr(obs_cost, "hkernel", None)
            if hk is None:
                raise ValueError("lambda_h > 0 needs obs_cost.hkernel (HKernel)")
            k = int(torch.randint(C - 1, (1,)).item())                 # one physical jump of the rollout
            u_k = frames[k].detach()
            ones, zeros = torch.ones(B, device=dev, dtype=x.dtype), torch.zeros(B, device=dev, dtype=x.dtype)
            g_on, G = fwd(student, u_k, frame_t[k], frame_t[k + 1], scale=ones, return_grad=True)
            g_off = fwd(student, u_k, frame_t[k], frame_t[k + 1], scale=zeros)
            G = G[:, -1:].detach()                                     # gradient channel
            l_extra = l_extra + self.lambda_h * ((g_on - g_off) + hk(G)).pow(2).mean()
        if self.lambda_sp_tw > 0:
            tau = self.sp_tw_taumax * torch.rand(B0, device=dev, dtype=x.dtype).clamp(min=0.05)
            IC = x[:, :1]
            # targets with gaps (SIC/ASIP): the gaps of the IC are filled with the (detached) ensemble mean of the
            # rollout's IC, so that no NaN enters the network; they are not scored (unobs0 below)
            ic_fill = traj[:, :1].detach().reshape(B0, M, 1, H, W).mean(1)
            IC_in = torch.where(torch.isfinite(IC), IC, ic_fill)
            x_sp = tau.view(B0, 1, 1, 1) * self.sigma_max * torch.randn_like(IC) + (1 - tau.view(B0, 1, 1, 1)) * IC_in
            t_sp = sb + tau * (1 - sb)
            pred = _fwd(student, x_sp, y, t_sp, torch.full_like(t_sp, sb), sb, obs_cost=obs_cost,
                        prior_cost=prior_cost, lambda_reg=lambda_reg, conditioning_mode=self.conditioning_mode,
                        **kwargs)
            unobs0 = (torch.isnan(y[:, :1]) & torch.isfinite(IC)).to(x.dtype)
            l_extra = l_extra + self.lambda_sp_tw * (((pred - torch.nan_to_num(IC)) ** 2) * unobs0).sum() \
                / unobs0.sum().clamp(min=1.0)
        loss = (self.lambda_semi * l_semi + self.lambda_traj * l_traj
                + self.lambda_obs * l_obs + self.lambda_ae * l_ae + l_extra)
        times = torch.tensor([1.0] + frame_t, device=dev)
        # loss_IC slot (unused by the CRPS objective) carries the constraint terms for logging (L_IC)
        return VarDynCMOutput(loss, l_semi, l_extra, l_traj, l_obs, l_ae, self.final_timesteps, times)


# ── Sampling ─────────────────────────────────────────────────────────────────

class VarDynCMSamplingAndEditing:
    """
    Consistency sampling for VarDynCM.

    Replaces ConsistencySamplingAndEditingDynamicalSystems for VarDynCM:
    uses _fwd at each step so that variational gradient / obs conditioning
    (conditioning_mode = "grad" | "obs" | "obs+grad") is applied during
    inference — not just during training.

    Without this, the model trains WITH grad_cond but samples WITHOUT it,
    causing a train/inference mismatch that produces smooth / unconditioned
    outputs regardless of the training conditioning mode.

    Same output format as ConsistencySamplingAndEditingDynamicalSystems:
      returns (final_x, all_xs_stacked, phys_frame_indices)
    """

    def __init__(
        self,
        sigma_max:         float = 3.0,
        spinup_boundary:   float = 0.7,
        conditioning_mode: str   = "none",
        frame_grid:        bool  = False,
    ):
        self.sigma_max         = sigma_max
        self.spinup_boundary   = spinup_boundary
        self.conditioning_mode = conditioning_mode
        # (rebuttal) frame_grid=True: one jump 1 -> sb (initial condition), then one jump per frame, i.e. the
        # grid VarDynCMCRPSTraining is trained and scored on (C network calls); `nsteps` is then ignored.
        self.frame_grid        = frame_grid

    def __call__(
        self,
        model:         nn.Module,
        noise:         Tensor,                       # (B, 1, H, W)  unit normal
        y:             Tensor,                       # (B, C, H, W)  observations
        nsteps:        int,
        obs_cost:      Optional[nn.Module]    = None,
        prior_cost:    Optional[nn.Module]    = None,
        lambda_reg:    Optional[nn.Parameter] = None,
        clip_denoised: bool                   = False,
        **kwargs,
    ):
        sb    = self.spinup_boundary
        dev   = noise.device
        dtype = noise.dtype
        n_frames = getattr(self, "n_frames", None) or y.shape[1]   # (rebuttal, SIC) y may carry extra channels
        if getattr(self, "frame_grid", False):
            C = n_frames
            frame_t = [sb * (C - 1 - k) / max(C - 1, 1) for k in range(C)]
            frame_t[-1] = max(frame_t[-1], 1e-8)
            # (rebuttal) refine_by_nsteps: every segment of the frame grid split into K = nsteps uniform jumps
            # (grids that contain the frame times, NFE = K * C), for the NFE sweep / composition-gap test.
            K = max(int(nsteps), 1) if getattr(self, "refine_by_nsteps", False) else 1
            knots = [1.0] + frame_t
            tl = [knots[0]]
            for a, b in zip(knots[:-1], knots[1:]):
                tl += [a + (b - a) * (j + 1) / K for j in range(K)]
            times = torch.tensor(tl, device=dev, dtype=dtype)
            nsteps = len(times)
        else:
            times = torch.linspace(1.0, 1e-8, nsteps, device=dev, dtype=dtype)

        x      = noise * self.sigma_max
        all_xs = [x]

        for i in range(nsteps - 1):
            tc = torch.full((noise.shape[0],), times[i].item(),     device=dev, dtype=dtype)
            tn = torch.full((noise.shape[0],), times[i + 1].item(), device=dev, dtype=dtype)
            x = _fwd(
                model, x, y, tc, tn, sb,
                obs_cost=obs_cost, prior_cost=prior_cost, lambda_reg=lambda_reg,
                conditioning_mode=self.conditioning_mode,
                **kwargs,
            )
            if clip_denoised:
                x = x.clamp(-1.0, 1.0)
            cr = getattr(self, "clip_range", None)
            if cr is not None and times[i + 1].item() <= sb + 1e-6:
                # (ICML, SIC) projection of every physical state on the admissible range (normalised units)
                x = x.clamp(cr[0], cr[1])
            all_xs.append(x)

        # Physical frame indices — IC first (same convention as DynCM sampler)
        phys_steps = torch.linspace(0.0, sb, n_frames).tolist()
        times_cpu  = times.cpu()
        phys_frame_indices = [
            max(1, torch.argmin(torch.abs(times_cpu - t_k)).item())
            for t_k in phys_steps
        ]
        phys_frame_indices = phys_frame_indices[::-1]

        return x, torch.stack(all_xs, dim=0), phys_frame_indices


# ── Starting-state helper ─────────────────────────────────────────────────────

def _get_start(x: Tensor, noise: Tensor, t_curr: Tensor, sb: float, sigma_max: float) -> Tensor:
    """
    Spin-up (t > sb)  : τ · σ_max · noise  +  (1-τ) · IC     where τ = (t-sb)/(1-sb)
    Physical (t ≤ sb) : nearest GT frame at physical anchor t_k = sb·(C-1-k)/(C-1)

    τ(t) is the cumulative c_skip product from t=1 to t under the boundary-
    relative preconditioning c_skip=(t'-sb)/(t-sb).  The interpolation between
    noise and IC matches what the sampling trajectory produces when the model
    is correct, ensuring training and inference see the same distribution.
    """
    B, C, H, W = x.shape
    device, dtype = x.device, t_curr.dtype

    frame_times = torch.tensor(
        [sb * (C - 1 - k) / max(C - 1, 1) for k in range(C)],
        device=device, dtype=dtype,
    )  # [sb, ..., 0]

    IC  = x[:, [0], :, :]
    tau = ((t_curr - sb) / (1.0 - sb)).clamp(min=0).view(B, 1, 1, 1)
    x_start = tau * noise * sigma_max + (1.0 - tau) * IC

    is_phys = t_curr <= sb
    if is_phys.any():
        t_phys  = t_curr[is_phys].unsqueeze(1)
        nearest = (frame_times.unsqueeze(0) - t_phys).abs().argmin(dim=1)
        b_phys  = torch.where(is_phys)[0]
        x_start = x_start.clone()
        x_start[b_phys] = x[b_phys, nearest, :, :].unsqueeze(1)

    return x_start
