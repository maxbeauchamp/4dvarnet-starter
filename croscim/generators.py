"""
generators.py
=============
One conditional flow-matching generator G_l of the cascade (formulation
section 4): Swin U-Net velocity network (FMSwinWrapper) + LogScaleModel, the
masked NLL velocity loss of the former CROSCIM FM model (same censoring
rule), and Heun sampling with FlowMatchingSampler.

For the detail levels (dX_M, dX_H) both the noise and the velocity are
projected by Pi0 = I - PR, so samples satisfy R dX = 0 exactly.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .fm import (
    FMSwinWrapper,
    FlowMatchingSampler,
    LogScaleModel,
    neglogcdf,
    neglogpdf,
    sample_uniform_time,
)

Proj = Optional[Callable[[Tensor], Tensor]]


class _Velocity:
    """Velocity callable for FlowMatchingSampler, with Pi0 projection and
    guidance v_w = v(.|null) + w [v(.|c) - v(.|null)]."""

    def __init__(self, net, n_state, proj: Proj = None, cond_null: Optional[Tensor] = None, w: float = 1.0):
        self.net, self.n_state, self.proj, self.cond_null, self.w = net, n_state, proj, cond_null, w

    def __call__(self, in_tensor, pseudo_time, mask=None):
        v = self.net(in_tensor, pseudo_time=pseudo_time, mask=mask)
        if self.cond_null is not None and self.w != 1.0:
            z = in_tensor[:, :self.n_state]
            v0 = self.net(torch.cat([z, self.cond_null], 1), pseudo_time=pseudo_time, mask=mask)
            v = v0 + self.w * (v - v0)
        return self.proj(v) if self.proj is not None else v


class Generator(nn.Module):

    def __init__(self, n_state: int, n_cond: int, grid: tuple[int, int], res_km: float, swin: dict):
        super().__init__()
        self.n_state, self.res_km = n_state, res_km
        self.net = FMSwinWrapper(n_input=n_state + n_cond, n_output=n_state, grid_size=grid,
                                 resolution_km=res_km, **swin)
        self.log_scale = LogScaleModel(n_embedding=64, n_time_in=1, n_res_in=1, n_augment_in=3, n_vars=n_state)

    def _log_scale(self, t: Tensor) -> Tensor:
        bsz = t.shape[0]
        return self.log_scale(t.view(bsz, 1), t.new_zeros(bsz, 3), t.new_full((bsz, 1), self.res_km)).view(bsz, -1, 1, 1)

    def loss(self, z1: Tensor, m: Tensor, cond: Tensor, valid: Tensor, floor: Optional[Tensor] = None,
             lo: Optional[Tensor] = None, hi: Optional[Tensor] = None, proj: Proj = None,
             noise: Optional[Tensor] = None, t: Optional[Tensor] = None, tobit: bool = False,
             margin: Optional[Tensor] = None, censor: Optional[Tensor] = None):
        """Masked NLL of the velocity; m is a mask or per-pixel weights (weighted
        mean per channel). Returns (per-channel loss [C], channel has-data
        flags [C], one-step prediction z1_hat, pseudo-time t).

        Censoring: the former CROSCIM rule switches to a CDF when the
        prediction leaves the bounds, -log P(latent <= target) above hi: a
        target at the bound penalises any overshoot, so an uncertain prediction
        stays inside (pack ice lost, open water iced, compounded by the N1
        rollouts). tobit=True: a target at a bound is censored, -log P(latent
        >= hi) (or <= lo), and the sampler clamps the overshoot back onto it.
        margin (with tobit; latent units, broadcast on z1, inf: none): the
        censored target is the interval [lo - margin, lo] (or [hi, hi +
        margin]): a prediction just past the bound stays free, one far past it
        is penalised (plain Tobit let open-water predictions sink far below 0
        and pulled the thin ice next to them down).
        censor (with tobit; bool, broadcast on z1, None: every channel): the
        channels censored at their bounds; the others score a target at a bound
        as any value (plain NLL, no censoring rule)."""
        t = sample_uniform_time(z1) if t is None else t
        eps = torch.randn_like(z1) if noise is None else noise
        if proj is not None:
            eps = proj(eps)
        zt = t * z1 + (1 - t) * eps
        u = z1 - eps
        v = self.net(torch.cat([zt, cond], 1), pseudo_time=t.view(-1, 1), mask=valid)
        if proj is not None:
            v = proj(v)
        ls = self._log_scale(t)
        sigma = torch.exp(ls) if floor is None else torch.sqrt(torch.exp(2 * ls) + floor ** 2)
        r = (u - v) / sigma
        nll = neglogpdf(r, sigma.log())
        z_pred = zt + (1 - t) * v
        if lo is not None and tobit:
            at_lo, at_hi = neglogcdf(r), neglogcdf(-r)
            if margin is not None:
                d = margin / ((1 - t) * sigma)                  # the margin in units of r
                at_lo, at_hi = neglog_interval(r, r - d), neglog_interval(r + d, r)
            c = torch.ones_like(z1, dtype=torch.bool) if censor is None else censor
            nll = torch.where(c & (z1 <= lo + 1e-4), at_lo, torch.where(c & (z1 >= hi - 1e-4), at_hi, nll))
        elif lo is not None:
            # censoring at the bounds (same rule as the former CROSCIM FM model)
            nll = torch.where(z_pred <= lo, neglogcdf(-r), torch.where(z_pred >= hi, neglogcdf(r), nll))
        mf = m.to(nll.dtype)
        per_ch = (nll * mf).sum((0, 2, 3)) / mf.sum((0, 2, 3)).clamp_min(1)
        return per_ch, (m > 0).any(3).any(2).any(0), z_pred, t

    @torch.no_grad()
    def sample(self, cond: Tensor, valid: Tensor, n_steps: int, proj: Proj = None,
               lo: Optional[Tensor] = None, hi: Optional[Tensor] = None,
               cond_null: Optional[Tensor] = None, w: float = 1.0,
               generator: Optional[torch.Generator] = None, temp=None) -> Tensor:
        """Heun sample; `generator` fixes the initial noise (paired noise).
        temp (float or tensor broadcast on [B, n_state, H, W], None: 1): scale of
        the initial noise (sampling temperature; < 1 narrows the law)."""
        shape = (cond.shape[0], self.n_state, *cond.shape[-2:])
        eps = torch.randn(shape, generator=generator, device=cond.device, dtype=cond.dtype)
        if temp is not None:
            eps = eps * (temp.to(eps.dtype) if torch.is_tensor(temp) else temp)
        if proj is not None:
            eps = proj(eps)
        bounds = (lo, hi) if lo is not None else None
        sampler = FlowMatchingSampler(model=_Velocity(self.net, self.n_state, proj, cond_null, w),
                                      n_steps=n_steps, second_order=True, censoring=bounds is not None)
        return sampler.sample(eps, cond, latent_bounds=bounds, mask=valid)


def neglog_interval(a: Tensor, b: Tensor) -> Tensor:
    """-log(Phi(a) - Phi(b)), a >= b, stable in both tails (b = -inf: -log Phi(a))."""
    flip = b > 0  # both in the upper tail: Phi(a) - Phi(b) = Phi(-b) - Phi(-a)
    a, b = torch.where(flip, -b, a), torch.where(flip, -a, b)
    la, lb = -neglogcdf(a), -neglogcdf(b)
    return -(la + torch.log1p(-torch.exp(lb - la).clamp(max=1 - 1e-7)))


def channel_mean(per_ch: Tensor, has: Tensor) -> Tensor:
    """Mean of the per-channel losses over channels with data; 0 if none, kept
    in the graph (a batch without any target must still backpropagate)."""
    return per_ch[has].mean() if has.any() else per_ch.sum() * 0.0
