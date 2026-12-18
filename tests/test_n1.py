"""Phase 6-7 tests: the transition network N1 (LitCascadeN1), mode A / B
rollouts, interventions and diagnostics, with tiny backbones on synthetic
batches. Run from the repo root, e.g.:

    pytest tests/test_n1.py
"""
import pytest
import torch

from croscim import rollout as R
from croscim.cascade import N_X, N_Z, Z_NAMES, _warp
from croscim.transition import LitCascadeN1, only_last_day
from tests.test_n0 import TINY, make_batch, make_model


@pytest.fixture(scope="module")
def days():
    return [make_batch(seed=k) for k in range(3)]


@pytest.fixture(scope="module")
def n1():
    torch.manual_seed(0)
    return LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2)


def test_init_from_n0(n1):
    assert n1.nets.n_loaded > 0  # G_C^0 weights reused wherever shapes match
    assert not any(p.requires_grad for p in n1.nets.enc.parameters())
    assert not any(p.requires_grad for p in n1.n0.parameters())


def test_only_last_day_masks_the_window(days):
    b = only_last_day(days[1])
    assert b["in_C_cimr_w"][:, :-1].sum() == 0 and b["in_H_w"][:, :-1].sum() == 0
    assert torch.all(b["pts"][..., 4][b["pts_valid"]] == 0)
    assert torch.isnan(b["f_C"][:, :-2]).all() and torch.equal(b["f_C"][:, -1:].isnan(), days[1]["f_C"][:, -1:].isnan())


def test_pushforward_loss_backward(n1, days, monkeypatch):
    monkeypatch.setattr(n1, "k_now", lambda n: 2)
    out = n1.losses(days)
    assert {"X_k1", "S_k1", "psi_k1", "X_k2"} <= set(out) and torch.isfinite(out["loss"])
    n1.zero_grad()
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in n1.nets.gen.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in n1.nets.e_state.parameters())


def test_rollout_mode_a_paired_noise_and_guidance(n1, days):
    z1, psi = R.rollout(n1, days, 2, w=1.0, seed=4)
    z2, _ = R.rollout(n1, days, 2, w=1.0, seed=4)
    z0, _ = R.rollout(n1, days, 2, w=0.0, seed=4)
    assert z1.shape == (1, 3, N_Z, 64, 64) and psi.shape == (1, 3, n1.d_psi, 64, 64)
    assert torch.equal(z1, z2)
    assert torch.equal(z1[:, 0], z0[:, 0]) and not torch.equal(z1[:, 1], z0[:, 1])
    hist = z1[:, :, Z_NAMES.index("h_ow"):Z_NAMES.index("h_pack") + 1].sum(2)
    assert torch.allclose(hist, torch.ones_like(hist), atol=1e-5)


def test_prescription_holds(n1, days):
    names = ["edge_density"]
    s_star = torch.full((1, 1, 64, 64), 0.3)
    z, _ = R.rollout(n1, days, 2, seed=1, intervention=R.prescribe(lambda k: s_star, names))
    assert torch.allclose(z[:, 1:, Z_NAMES.index("edge_density")], torch.full((1, 2, 64, 64), 0.3))


def test_mode_b_replaces_s_by_fine_statistics(n1, days):
    za, _ = R.rollout(n1, days, 1, seed=2, mode="A")
    zb, _ = R.rollout(n1, days, 1, seed=2, mode="B")
    assert torch.equal(za[:, 1, :N_X], zb[:, 1, :N_X]) and not torch.equal(za[:, 1, N_X:], zb[:, 1, N_X:])


def test_diagnostics_run(n1, days):
    gaps = R.loss_gaps(n1, days)
    assert set(gaps) == {"I_up", "I_down_f", "I_down_X"} and all(torch.isfinite(v) for v in gaps.values())
    resp = R.response(n1, days, torch.tensor(0.1), ["edge_density"], 2, n_members=2)
    assert resp.shape == (1, 3, N_X, 64, 64) and torch.all(resp[:, 0] == 0)
    z, psi = R.rollout(n1, days, 0, seed=0)
    slope = R.controllability(n1.n0, days[0], z[:, 0], psi[:, 0], "sic_std", 0.05)
    assert torch.isfinite(slope)
    cmp = R.compare_modes(n1, days, 1)
    assert len(cmp) == 1 and cmp[0]["k"] == 1


def test_forcing_scenario(days):
    out = R.modify_forcing(days, d_t2m=2.0, rotate_deg=90.0)
    f0, f1 = days[0]["f_C"], out[0]["f_C"]
    ok = torch.isfinite(f0[:, :, 0])
    assert torch.allclose((f1[:, :, 0] - f0[:, :, 0])[ok], torch.tensor(2.0))
    assert torch.allclose(f1[:, :, 2][ok], -f0[:, :, 3][ok], atol=1e-6)


def test_frozen_and_ema_copies_stay_in_eval_mode(n1):
    n1.train()
    assert n1.nets.training and not n1.ema.training and not n1.n0.training and not n1.n0.ema.training
    assert not any(m.training for m in n1.n0.modules()) and not any(m.training for m in n1.ema.modules())


def test_mixed_precision_bf16(days):
    # trainer precision bf16-mixed / overfit.py: everything under autocast
    torch.manual_seed(0)
    n0 = make_model()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = n0.losses(days[0])
        out["loss"].backward()
        assert torch.isfinite(out["loss"])
        assert all(torch.isfinite(v) for v in n0.scores(days[0]).values())
        n1 = LitCascadeN1(n0=n0, swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2)
        assert torch.isfinite(n1.losses(days)["loss"])
        z, _ = R.rollout(n1, days, 1, seed=0)
        assert torch.isfinite(z).all()


def test_batch_without_any_target_still_backpropagates(n1, days, monkeypatch):
    monkeypatch.setattr(n1, "k_now", lambda n: 1)
    empty = [dict(d) for d in days]
    for d in empty:
        for k in ("tgt_C_m", "tgt_S_m", "tgt_dM_m", "tgt_dH_m", "tgt_M_m", "tgt_H_m"):
            d[k] = torch.zeros_like(d[k])
        d["in_C_cimr_w"], d["in_M_asip_w"], d["in_H_w"] = (torch.zeros_like(d[k]) for k in
                                                           ("in_C_cimr_w", "in_M_asip_w", "in_H_w"))
        d["pts_valid"] = torch.zeros_like(d["pts_valid"])
    out = n1.losses(empty)
    assert out["loss"] == 0 and out["loss"].requires_grad
    out["loss"].backward()


# ----------------------------------------------------- N1b (increment, state_input, raw_obs)

@pytest.fixture(scope="module")
def n1b():
    torch.manual_seed(0)
    return LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                        increment=True, state_input=True, raw_obs=True)


def test_n1b_loss_backward(n1b, days, monkeypatch):
    monkeypatch.setattr(n1b, "k_now", lambda n: 2)
    out = n1b.losses(days)
    assert torch.isfinite(out["loss"])
    n1b.zero_grad()
    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in n1b.nets.gen.parameters())


def test_n1b_zero_increment_is_persistence_and_bounds_hold(n1b, days, monkeypatch):
    nets = n1b.ema.module
    z, psi = n1b.analysis(days[0], 1)
    keep = n1b.keep(1, "cpu", train=False)
    real = nets.gen.sample
    monkeypatch.setattr(nets.gen, "sample", lambda cond, valid, n, **kw: torch.zeros(1, N_Z + n1b.d_psi, 64, 64))
    z1, psi1 = n1b.step(nets, days[1], z, psi, keep, 1)
    assert torch.allclose(z1, z, atol=1e-5) and torch.allclose(psi1, psi, atol=1e-5)
    monkeypatch.setattr(nets.gen, "sample", real)
    z1, _ = n1b.step(nets, days[1], z, psi, keep, 1)
    sic = z1[:, 0]
    assert sic.min() >= -1e-4 and sic.max() <= 1 + 1e-4 and z1[:, 1].min() >= -1e-4  # SIC in [0, 1], SIT >= 0


def test_n1c_background_targets(days, monkeypatch):
    torch.manual_seed(0)
    n1c = LitCascadeN1(n0=make_model(), swin=TINY, k_max=1, n_steps=1, push_steps=1, n_members=2,
                       increment=True, state_input=True, raw_obs=True, bg_sigma=0.5, analysis_steps=2)
    z, psi = n1c.analysis(days[0], 1)
    keep = n1c.keep(1, "cpu", train=False)
    z1_obs, m_obs, floor_obs = n1c.target(days[1])
    seen = {}
    real = n1c.nets.gen.loss

    def spy(z1, m, cond, valid, floor, lo, hi, **kw):
        seen.update(z1=z1, m=m, floor=floor)
        return real(z1, m, cond, valid, floor, lo, hi, **kw)
    monkeypatch.setattr(n1c.nets.gen, "loss", spy)
    out = n1c.step_loss(days[1], z, psi, keep)
    assert torch.isfinite(out["loss"])
    ocean = (days[1]["omega_c"] > 0)[:, None].expand_as(m_obs)
    bg = ocean & ~m_obs
    assert bg.any() and torch.all(seen["m"][ocean] > 0)            # every ocean cell has a target
    assert torch.all(seen["z1"][bg] == 0)                            # increment 0 = persistence where unobserved
    assert torch.allclose(seen["floor"][bg], torch.tensor(0.5))
    assert torch.equal(seen["floor"][m_obs], floor_obs[m_obs])        # observed targets unchanged


def test_n1d_drops_weak_cimr_targets(days):
    torch.manual_seed(0)
    kw = dict(n0=make_model(), swin=TINY, k_max=1, n_steps=1, push_steps=1, n_members=2)
    m_with = LitCascadeN1(**kw).target(days[1])[1]
    m_without = LitCascadeN1(**kw, weak_targets=False).target(days[1])[1]
    weak = days[1]["tgt_C_m"][:, 0] & (days[1]["tgt_C_sigma"][:, 0] > 0.1)
    assert weak.any() and torch.all(m_with[:, 0][weak]) and not m_without[:, 0][weak].any()
    strict = days[1]["tgt_C_m"][:, 0] & (days[1]["tgt_C_sigma"][:, 0] == 0)
    assert torch.equal(m_without[:, 0][strict], m_with[:, 0][strict])
    assert torch.equal(m_without[:, 2:], m_with[:, 2:])


def test_n1j_drops_the_weak_cimr_sic_target_only(days):
    torch.manual_seed(0)
    kw = dict(n0=make_model(), swin=TINY, k_max=1, n_steps=1, push_steps=1, n_members=2)
    m_with = LitCascadeN1(**kw).target(days[1])[1]
    m_without = LitCascadeN1(**kw, weak_sic=False).target(days[1])[1]
    weak = days[1]["tgt_C_m"][:, 0] & (days[1]["tgt_C_sigma"][:, 0] > 0.1)
    assert weak.any() and torch.all(m_with[:, 0][weak]) and not m_without[:, 0][weak].any()
    strict = days[1]["tgt_C_m"][:, 0] & (days[1]["tgt_C_sigma"][:, 0] == 0)
    assert torch.equal(m_without[:, 0][strict], m_with[:, 0][strict])
    assert torch.equal(m_without[:, 1:], m_with[:, 1:])  # thin SIT (weak CIMR) kept


def test_n1k_weak_cimr_sic_target_only_when_seen(days):
    torch.manual_seed(0)
    n1k = LitCascadeN1(n0=make_model(), swin=TINY, k_max=1, n_steps=1, push_steps=1, n_members=2, weak_sic="seen")
    weak = days[1]["tgt_C_m"][:, 0] & (days[1]["tgt_C_sigma"][:, 0] > 0.1)
    assert weak.any()
    seen = n1k.target(days[1], {"h": torch.ones(1, dtype=torch.bool)})[1]
    unseen = n1k.target(days[1], {"h": torch.zeros(1, dtype=torch.bool)})[1]
    assert torch.all(seen[:, 0][weak]) and not unseen[:, 0][weak].any()
    assert torch.equal(seen[:, 1:], unseen[:, 1:])  # thin SIT and the rest untouched


def test_n1m_dense_targets_from_the_n0_analysis(days, monkeypatch):
    torch.manual_seed(0)
    kw = dict(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2)
    z_s, m_s, f_s = LitCascadeN1(**kw).target(days[1])
    n1m = LitCascadeN1(**kw, increment=True, inc_scale=0.2, bg_advect=True, tobit=True,
                       dense_targets=True, dense_members=2, dense_steps=1, dense_sigma=0.05)
    a = torch.rand(1, N_Z, 64, 64)
    monkeypatch.setattr(n1m.n0, "sample_c", lambda *args, **kwargs: a)
    z, m, floor = n1m.target(days[1])
    ocean = (days[1]["omega_c"] > 0)[:, None].expand(-1, N_Z, -1, -1)
    assert torch.all(m[:, :N_Z][ocean])                                   # dense on the whole ocean
    strict = m_s[:, :N_Z] & (f_s[:, :N_Z] < 0.1 / n1m.nrm.z_std)         # ASIP / CRISTAL / open-water zeros
    strict[:, 0] &= days[1]["tgt_C_sigma"][:, 0] != 0.15
    assert torch.equal(z[:, :N_Z][strict], z_s[:, :N_Z][strict])
    weak = days[1]["tgt_C_m"][:, 0] & (days[1]["tgt_C_sigma"][:, 0] > 0.1) & ocean[:, 0]
    assert weak.any()
    assert torch.allclose(z[:, 0][weak], n1m.nrm.z(a)[:, 0][weak])       # weak CIMR -> N0 analysis
    assert torch.allclose(floor[:, 0][weak], torch.tensor(0.05))
    monkeypatch.setattr(n1m, "k_now", lambda n: 2)
    assert torch.isfinite(n1m.losses(days)["loss"])


def test_n1n_paired_dense_targets(days):
    torch.manual_seed(0)
    n1n = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                       increment=True, inc_scale=0.2, dense_targets=True, dense_members=1, dense_steps=1,
                       dense_paired=True, analysis_steps=1)
    n1n._dense_seed = 123
    # same day, same seed: the dense target is the initial analysis drawn with that noise
    z0, _ = n1n.analysis(days[0], 1, torch.Generator("cpu").manual_seed(123))
    z, m, _ = n1n.target(days[0])
    ocean = (days[0]["omega_c"] > 0)
    fill = ocean & ~n1n.n0.target_c(days[0])[1][:, 0]
    assert fill.any() and torch.allclose(z[:, 0][fill], n1n.nrm.z(z0)[:, 0][fill], atol=1e-5)
    assert torch.equal(n1n.target(days[0])[0], z)                      # deterministic given the seed
    assert torch.isfinite(n1n.losses(days)["loss"])


def test_n1f_scaled_increment_on_the_moved_state(days, monkeypatch):
    torch.manual_seed(0)
    n1f = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                       increment=True, state_input=True, raw_obs=True, bg_sigma=0.15, inc_scale=0.2,
                       bg_advect=True)
    monkeypatch.setattr(n1f, "k_now", lambda n: 2)
    out = n1f.losses(days)
    assert torch.isfinite(out["loss"]) and "drift_alpha" in out
    n1f.zero_grad()
    out["loss"].backward()
    assert n1f.drift.grad is not None and n1f.drift.grad.abs().sum() > 0
    assert any(p is n1f.drift for p in n1f.configure_optimizers()["optimizer"].param_groups[0]["params"])
    # zero increment: the state moved by the free drift; no wind: persistence
    nets = n1f.ema.module
    z, psi = n1f.analysis(days[0], 1)
    keep = n1f.keep(1, "cpu", train=False)
    monkeypatch.setattr(nets.gen, "sample", lambda cond, valid, n, **kw: torch.zeros(1, N_Z + n1f.d_psi, 64, 64))
    z1, _ = n1f.step(nets, days[1], z, psi, keep, 1)
    base = n1f.base(days[1], z, psi)
    assert torch.allclose(n1f.state_n(z1, _), base, atol=1e-5) and not torch.allclose(base, n1f.state_n(z, psi))
    calm = dict(days[1])
    calm["f_C"] = days[1]["f_C"].clone()
    calm["f_C"][:, :, 2:4] = 0.0
    assert torch.allclose(n1f.base(calm, z, psi), n1f.state_n(z, psi), atol=1e-5)


def test_bicubic_warp_diffuses_less(days, monkeypatch):
    # half a cell to +x on a sharp field: bilinear averages neighbours, bicubic keeps more variance
    x = torch.rand(1, 1, 1, 32, 32)
    w = torch.ones_like(x)
    disp = torch.zeros(1, 1, 2, 4, 4)
    disp[:, :, 0] = 0.5 * 1000.0
    var = {m: _warp(x, w, disp, 1000.0, m)[0][..., 4:-4, 4:-4].var() for m in ("bilinear", "bicubic")}
    assert var["bicubic"] > 1.2 * var["bilinear"]
    one = _warp(torch.ones_like(x), w, disp, 1000.0, "bicubic")[0][..., 4:-4, 4:-4]
    assert torch.allclose(one, torch.ones_like(one), atol=1e-4)
    # the moved state stays within the physical bounds
    torch.manual_seed(0)
    n1g = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                       increment=True, bg_sigma=0.05, inc_scale=0.2, bg_advect=True, warp_mode="bicubic")
    z, psi = n1g.analysis(days[0], 1)
    base, s0 = n1g.base(days[1], z, psi), n1g.state_n(z, psi)
    moved = base != s0  # cells left in place keep the (untrained) state as is
    assert moved.any()
    assert torch.all((base >= n1g.lo) & (base <= n1g.hi) | ~moved)
    monkeypatch.setattr(n1g, "k_now", lambda n: 2)
    assert torch.isfinite(n1g.losses(days)["loss"])


def test_tobit_censoring_lets_targets_at_a_bound_overshoot(n1, monkeypatch):
    gen = n1.nets.gen
    c, t = gen.n_state, torch.full((1, 1, 1, 1), 0.5)
    lo, hi = torch.full((1, c, 1, 1), -1.0), torch.zeros(1, c, 1, 1)
    eps, m, cond = torch.zeros(1, c, 8, 8), torch.ones(1, c, 8, 8, dtype=torch.bool), torch.zeros(1, 1, 8, 8)

    def nll(z1, z_pred, tobit, bounds=True):
        v = (z_pred - t * z1 - (1 - t) * eps) / (1 - t)  # velocity giving that one-step prediction
        monkeypatch.setattr(gen.net, "forward", lambda x, pseudo_time, mask: v.expand(1, c, 8, 8))
        b = (lo, hi) if bounds else (None, None)
        return gen.loss(torch.full((1, c, 8, 8), z1), m, cond, None, None, *b, noise=eps, t=t, tobit=tobit)[0].mean()

    with torch.no_grad():
        # target at hi (pack ice): Tobit does not penalise the overshoot, the former rule does
        assert nll(0.0, 0.5, True) < nll(0.0, 0.0, True)
        assert nll(0.0, 0.5, False) > nll(0.0, 0.0, False)
        # at lo (open water), mirror
        assert nll(-1.0, -1.5, True) < nll(-1.0, -1.0, True)
        # target inside the bounds: Gaussian NLL, as without bounds
        assert torch.allclose(nll(-0.5, -0.2, True), nll(-0.5, -0.2, True, bounds=False))


def test_inc_scale_sic(days, monkeypatch):
    torch.manual_seed(0)
    n1i = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                       increment=True, bg_sigma=0.05, inc_scale=0.2, inc_scale_sic=0.05, tobit=True)
    sc = n1i.inc_sc()
    assert sc[0, Z_NAMES.index("SIC"), 0, 0] == 0.05 and torch.all(sc[0, 1:] == 0.2)
    monkeypatch.setattr(n1i, "k_now", lambda n: 2)
    assert torch.isfinite(n1i.losses(days)["loss"])
    # a unit increment moves SIC by 0.05 and the other channels by 0.2 (normalised)
    nets = n1i.ema.module
    z, psi = n1i.analysis(days[0], 1)
    keep = n1i.keep(1, "cpu", train=False)
    monkeypatch.setattr(nets.gen, "sample", lambda cond, valid, n, **kw: torch.ones(1, N_Z + n1i.d_psi, 64, 64))
    z1, psi1 = n1i.step(nets, days[1], z, psi, keep, 1)
    d = n1i.state_n(z1, psi1) - n1i.base(days[1], z, psi)
    assert torch.allclose(d[:, 0], torch.full_like(d[:, 0], 0.05), atol=1e-5)
    assert torch.allclose(d[:, N_Z:], torch.full_like(d[:, N_Z:], 0.2), atol=1e-5)


def test_non_finite_steps_are_skipped(n1, days, monkeypatch):
    monkeypatch.setattr(n1, "losses", lambda batch: {"loss": torch.tensor(float("nan"))})
    monkeypatch.setattr(n1, "log", lambda *a, **k: None)
    assert n1.training_step(days, 0) is None
    p = next(n1.nets.gen.parameters())
    p.grad = torch.full_like(p, float("nan"))

    class Opt:
        def zero_grad(self, set_to_none=True):
            for q in n1.parameters():
                q.grad = None
    n1.on_before_optimizer_step(Opt())
    assert p.grad is None and n1._skipped == 2


def test_one_step_bias_script(days):
    import os
    import sys
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from one_step_bias import VARIANTS, pair_stats
    torch.manual_seed(0)
    n1n = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                       increment=True, inc_scale=0.2, tobit=True)
    res = pair_stats(n1n, days[0], days[1], seed=3, members=2, w=0.0, ana_steps=1, n_steps=1)
    r = res["all"]
    assert all(f"{v}_bias_SIT" in r for v in VARIANTS) and 0 <= r["raw_below0_SIT"] <= 1
    assert r["raw_clip_spread_SIC"] >= 0 and r["n"] > 0
    for v in ("bounded", "raw_clip"):
        assert 0 <= r[f"{v}_p15"] <= 1 and 0 <= r[f"{v}_p90"] <= r[f"{v}_p15"]
    assert 0 <= r["tgt_p90"] <= r["tgt_p15"] <= 1
    from one_step_bias import chain_stats
    ch = chain_stats(n1n, days, seed=3, members=2, w=0.0, ana_steps=1, n_steps=1, k_max=2)
    assert len(ch["all"]) == 2 and all(0 <= r["p90"] <= r["p15"] <= 1 and r["spread"] >= 0 for r in ch["all"])


def test_n1o_dense_increment_targets(days):
    torch.manual_seed(0)
    kw = dict(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, increment=True,
              inc_scale=0.2, dense_targets=True, dense_members=1, dense_steps=1, dense_paired=True, analysis_steps=1)
    n1o = LitCascadeN1(dense_increment=True, **kw)
    n1o._dense_seed = 123
    a0, _ = n1o.analysis(days[0], 1, torch.Generator("cpu").manual_seed(123))
    a1, _ = n1o.analysis(days[1], 1, torch.Generator("cpu").manual_seed(123))
    a2, _ = n1o.analysis(days[2], 1, torch.Generator("cpu").manual_seed(123))
    ocean = days[1]["omega_c"] > 0
    fill = ocean & ~n1o.n0.target_c(days[1])[1][:, 0]
    # step 1 from A_t: as N1n (A_t+1)
    n1o._dense_prev = a0
    z, _, _ = n1o.target(days[1], z_in=a0)
    assert torch.allclose(z[:, 0][fill], n1o.nrm.z(a1)[:, 0][fill], atol=1e-4)
    # step 2 from another state: that state + (A_t+2 - A_t+1), within the bounds
    z_in = a1 + 0.1
    fill2 = (days[2]["omega_c"] > 0) & ~n1o.n0.target_c(days[2])[1][:, 0]
    z, _, _ = n1o.target(days[2], z_in=z_in)
    want = n1o.nrm.z(z_in + (a2 - a1)).clamp(n1o.lo[0, 0].item(), n1o.hi[0, 0].item())
    assert torch.allclose(z[:, 0][fill2], want[:, 0][fill2], atol=1e-4)
    assert torch.isfinite(n1o.losses(days)["loss"])


def test_n1p_relaxed_dense_increment_and_raw_clip_rollout(days):
    import math
    torch.manual_seed(0)
    n1p = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, increment=True,
                       inc_scale=0.2, dense_targets=True, dense_members=1, dense_steps=1, dense_paired=True,
                       analysis_steps=1, dense_increment=True, dense_relax_days=7)
    n1p._dense_seed = 123
    a1, _ = n1p.analysis(days[1], 1, torch.Generator("cpu").manual_seed(123))
    a2, _ = n1p.analysis(days[2], 1, torch.Generator("cpu").manual_seed(123))
    n1p._dense_prev = a1
    z_in = a1 + 0.1
    fill = (days[2]["omega_c"] > 0) & ~n1p.n0.target_c(days[2])[1][:, 0]
    z, _, _ = n1p.target(days[2], z_in=z_in)
    r = 1 - math.exp(-1 / 7)
    want = n1p.nrm.z(z_in + (a2 - a1) + r * (a1 - z_in)).clamp(n1p.lo[0, 0].item(), n1p.hi[0, 0].item())
    assert torch.allclose(z[:, 0][fill], want[:, 0][fill], atol=1e-4)
    # raw-clip rollout: sampled without censoring, within the bounds after Pi_S
    zr, _ = R.rollout(n1p, days, 2, w=0.0, seed=1, bounded=False)
    zb, _ = R.rollout(n1p, days, 2, w=0.0, seed=1)
    sic = zr[:, :, Z_NAMES.index("SIC")]
    assert torch.isfinite(zr).all() and sic.min() >= 0 and sic.max() <= 1
    assert torch.equal(zr[:, 0], zb[:, 0])


def test_n1r_tobit_margin(days, monkeypatch):
    from croscim.generators import neglog_interval
    from croscim.fm import neglogcdf
    norm = torch.distributions.Normal(0.0, 1.0)
    a, b = torch.tensor([0.5, -3.0, 4.0, 1.0]), torch.tensor([-0.5, -5.0, 3.0, -float("inf")])
    want = -torch.log(norm.cdf(a) - norm.cdf(b))
    assert torch.allclose(neglog_interval(a, b), want, rtol=1e-4)
    assert torch.allclose(neglog_interval(a[-1:], b[-1:]), neglogcdf(a[-1:]))
    torch.manual_seed(0)
    kw = dict(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, increment=True,
              inc_scale=0.2, tobit=True)
    n1r = LitCascadeN1(tobit_margin={"SIC": 0.05, "SIT": 0.1, "HS": 0.05}, **kw)
    mg = n1r.tobit_margin()
    i_sit = Z_NAMES.index("SIT")
    assert torch.isfinite(mg[0, i_sit]) and torch.isinf(mg[0, Z_NAMES.index("h_pack")])
    assert torch.allclose(mg[0, i_sit], 0.1 / n1r.nrm.z_std[0, i_sit] / 0.2)
    # one pixel, target at the lower bound: margin inf = plain Tobit; a finite margin
    # penalises a prediction far below the bound, not one just below it
    gen = n1r.nets.gen
    z1 = torch.zeros(1, 1, 1, 1)
    lo, hi = torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), 10.0)
    t, eps = torch.full((1, 1, 1, 1), 0.5), torch.zeros(1, 1, 1, 1)

    def nll(pred, margin):  # velocity such that the one-step prediction is `pred`
        monkeypatch.setattr(gen.net, "forward", lambda x, **k: torch.full_like(x[:, :1], 2 * pred))
        monkeypatch.setattr(gen, "n_state", 1, raising=False)
        cond = torch.zeros(1, 0, 1, 1)
        return gen.loss(z1, torch.ones(1, 1, 1, 1, dtype=torch.bool), cond, torch.ones(1, 1, 1, 1, dtype=torch.bool),
                        None, lo, hi, noise=eps, t=t, tobit=True, margin=margin)[0][0]
    inf = torch.full((1, 1, 1, 1), float("inf"))
    assert torch.allclose(nll(-3.0, inf), nll(-3.0, None))
    m = torch.full((1, 1, 1, 1), 0.5)
    assert nll(-3.0, m) > nll(-3.0, None) + 1.0          # far below: penalised
    assert nll(-0.2, m) < nll(-3.0, m)
    assert torch.isfinite(n1r.losses(days)["loss"])


def test_rollout_movie_gif_and_stills(n1, days, tmp_path):
    import os
    import sys
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from rollout_movie import collect, render
    maps, curves, boxes, info = collect(n1, days, 2, members=2, w=0.0, n_steps=1, raw_clip=False, iy0=0, ix0=0)
    assert len(maps["CROSCIM"]["H"]["SIC"]) == 3 and "SIT" not in maps["truth"]["H"]
    assert maps["CROSCIM"]["M"]["SIT"][0].shape == maps["land"]["M"].shape
    assert maps["truth"]["H"]["SIC"][0].shape == maps["land"]["H"].shape
    assert curves["extent"]["truth"].shape == (3,) and (curves["volume"]["min"] <= curves["volume"]["max"]).all()
    dates = ["2022-01-01", "2022-01-02", "2022-01-03"]
    render(str(tmp_path), "2022-01-01", dates, maps, curves, boxes,
           {"members": 2, "w": 0.0, "sit_max": info["sit_max"]}, stills=[0, 2], fps=2)
    names = set(os.listdir(tmp_path))
    assert {"rollout_SIC_2022-01-01.gif", "rollout_SIT_2022-01-01.gif", "still_SIC_2022-01-01_t+2.pdf",
            "still_SIT_2022-01-01_t+0.png"} <= names


def test_n1s_open_water_without_thickness(days):
    from croscim import data as D
    from croscim.transition import zero_ow_thickness
    torch.manual_seed(0)
    n1s = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, increment=True,
                       inc_scale=0.2, tobit=True, bg_sigma=0.05, ow_thickness=True)
    i_sic, i_sit, i_hs = (Z_NAMES.index(n) for n in ("SIC", "SIT", "HS"))
    # loss mask: no SIT / HS where the SIC target is open water, untouched elsewhere
    z1 = torch.zeros(1, N_Z + n1s.d_psi, 4, 4)
    sic = torch.tensor([0.0, 0.03, 0.5, 1.0]).view(1, 4).expand(4, 4)
    z1[0, i_sic] = (sic - n1s.nrm.z_mean[0, i_sic]) / n1s.nrm.z_std[0, i_sic]
    m = torch.ones_like(z1, dtype=torch.bool)
    m2 = n1s.drop_ow_thickness(z1, m)
    assert not m2[0, i_sit, :, :2].any() and m2[0, i_sit, :, 2:].all() and not m2[0, i_hs, :, :2].any()
    assert m2[0, i_sic].all() and torch.equal(m2[:, N_Z:], m[:, N_Z:])
    # step: SIT = HS = 0 wherever SIC <= OPEN_WATER_SIC
    z = torch.rand(1, N_Z, 4, 4) + 0.1
    z[0, i_sic, 0] = 0.02
    zz = zero_ow_thickness(z)
    assert (zz[0, i_sit, 0] == 0).all() and (zz[0, i_hs, 0] == 0).all() and torch.equal(zz[0, :, 1:], z[0, :, 1:])
    zr, _ = R.rollout(n1s, days, 2, w=0.0, seed=1)
    ow = zr[:, 1:, i_sic] <= D.OPEN_WATER_SIC
    assert (zr[:, 1:, i_sit][ow] == 0).all()
    assert torch.isfinite(n1s.losses(days)["loss"])


def test_rollout_movie_params_with_drift(tmp_path):
    import os
    import sys
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from rollout_movie import collect, render, tolist
    import json
    torch.manual_seed(0)
    n1d = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, increment=True,
                       state_input=True, bg_advect=True)
    days = [make_batch(seed=k) for k in range(3)]
    maps, curves, boxes, info = collect(n1d, days, 2, members=2, w=0.0, n_steps=1, raw_clip=False, iy0=0, ix0=0)
    assert len(maps["drift"]) == 3 and maps["drift"][1].shape == (2, 64, 64)
    assert set(curves["hist"]) == {"h_ow", "h_thin", "h_mid", "h_pack"} and curves["hs"]["truth"].shape == (3,)
    json.dumps(tolist(curves))
    render(str(tmp_path), "2022-01-01", ["2022-01-01", "2022-01-02", "2022-01-03"], maps, curves, boxes,
           {"members": 2, "w": 0.0, "sit_max": info["sit_max"], "hs_max": info["hs_max"]}, stills=[1], fps=2)
    assert {"rollout_params_2022-01-01.gif", "still_params_2022-01-01_t+1.png"} <= set(os.listdir(tmp_path))


def test_n1t_extra_forcing_and_n0_finetune(days):
    from croscim.cascade import FORCING_X
    norm = {k: [0.0, 1.0] for k in FORCING_X}
    gen = torch.Generator().manual_seed(3)
    days8 = [{**b, "f_C": torch.cat([b["f_C"], torch.rand(*b["f_C"].shape, generator=gen)], 2)} for b in days]
    torch.manual_seed(0)
    n0 = make_model()
    ref = n0.encode(n0.nets, dict(days[0]))["f"]
    n1t = LitCascadeN1(n0=n0, swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, extra_forcing=norm,
                       finetune_n0=True)
    # zero weights on the new channels: N0 encodes the 8-channel forcing as it did the 4 first
    assert n0.forcing[-4:] == FORCING_X and n0.nets.e_f.net[0].in_channels == 15 * 9
    assert torch.allclose(n0.encode(n0.nets, dict(days8[0]))["f"], ref, atol=1e-5)
    assert torch.allclose(n0.encode(n0.ema.module, dict(days8[0]))["f"], ref, atol=1e-5)
    assert all(p.requires_grad for p in n1t.nets.enc.e_f.parameters())
    assert not any(p.requires_grad for p in n1t.nets.enc.e_cimr.parameters())
    assert all(p.requires_grad for p in n0.nets.parameters()) and not any(p.requires_grad for p in n0.ema.parameters())
    n1t.train()
    assert n0.nets.training and not n0.ema.training
    opt = n1t.configure_optimizers()["optimizer"]
    assert [g["initial_lr"] for g in opt.param_groups] == [n1t.hparams.lr, 1e-5]
    n1t.log = n1t.log_dict = lambda *a, **k: None
    loss = n1t.training_step(days8, 0)
    assert torch.isfinite(loss)
    loss.backward()
    w = n0.nets.e_f.net[0].weight.grad.view(-1, 15, 9)
    assert w[:, :, 4:8].abs().sum() > 0  # the new channels learn
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in n0.nets.gen.parameters())
    # checkpoint round trip: a fresh N1t (built from the original N0) takes the state
    torch.manual_seed(0)
    n1b = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                       extra_forcing=norm, finetune_n0=True)
    n1b.load_state_dict(n1t.state_dict())


def test_n1u_tobit_only_on_sic(days, monkeypatch):
    torch.manual_seed(0)
    n1u = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2, increment=True,
                       inc_scale=0.2, tobit=True, ow_thickness=True, tobit_vars=["SIC"])
    c = n1u.tobit_censor()
    assert c[0, Z_NAMES.index("SIC"), 0, 0] and not c[0, Z_NAMES.index("SIT"), 0, 0] and c.sum() == 1
    # one pixel, target at the lower bound, prediction far below it: censored (Tobit) costs ~0,
    # uncensored scores it as a plain value
    gen = n1u.nets.gen
    z1, lo, hi = torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1), torch.full((1, 1, 1, 1), 10.0)
    t, eps = torch.full((1, 1, 1, 1), 0.5), torch.zeros(1, 1, 1, 1)
    monkeypatch.setattr(gen.net, "forward", lambda x, **k: torch.full_like(x[:, :1], -6.0))
    monkeypatch.setattr(gen, "n_state", 1, raising=False)
    one = torch.ones(1, 1, 1, 1, dtype=torch.bool)

    def nll(censor):
        return gen.loss(z1, one, torch.zeros(1, 0, 1, 1), one, None, lo, hi, noise=eps, t=t, tobit=True,
                        censor=censor)[0][0]
    assert torch.allclose(nll(one), nll(None)) and nll(~one) > nll(one) + 1.0
    monkeypatch.undo()
    assert torch.isfinite(n1u.losses(days)["loss"])



def test_n1v_lambda_sic_weights_only_sic(days, monkeypatch):
    # fixed per-channel NLL (1, 2, 3, ...): L_X = mean(1, 2, 3) = 2 at lambda_sic = 1,
    # mean(3 x 1, 2, 3) = 8 / 3 at 3; S / psi unchanged
    def x_loss(lam):
        torch.manual_seed(0)
        n1 = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                          increment=True, inc_scale=0.2, tobit=True, ow_thickness=True, tobit_vars=["SIC"],
                          lambda_sic=lam)
        n_ch = n1.lo.shape[1]
        per_ch, has = torch.arange(1.0, n_ch + 1.0), torch.ones(n_ch, dtype=torch.bool)
        monkeypatch.setattr(n1.nets.gen, "loss", lambda *a, **k: (per_ch, has, None, None))
        out = n1.losses(days)
        monkeypatch.undo()
        return out
    o1, o3 = x_loss(1.0), x_loss(3.0)
    assert torch.isclose(o3["X_k1"] / o1["X_k1"], torch.tensor(4.0 / 3))
    assert torch.isclose(o3["S_k1"], o1["S_k1"])



def test_sampling_temperature(days):
    from croscim.rollout import rollout
    torch.manual_seed(0)
    n1 = LitCascadeN1(n0=make_model(), swin=TINY, k_max=2, n_steps=1, push_steps=1, n_members=2,
                      increment=True, inc_scale=0.2, tobit=True)
    assert n1.temp_scale(1.0) is None
    t = n1.temp_scale(0.5, ["SIC"])
    assert t[0, Z_NAMES.index("SIC"), 0, 0] == 0.5 and t.sum() == t.numel() - 0.5
    z0, psi0 = n1.analysis(days[0], 1, torch.Generator("cpu").manual_seed(0))
    run = lambda seed, **k: rollout(n1, days, 2, w=0.0, seed=seed, sampler_steps=1, z0=z0, psi0=psi0, **k)[0]
    assert torch.equal(run(1), run(1, temp=1.0))
    # same initial state: the member spread of SIC at step 1 shrinks with the temperature
    # (psi keeps its noise and enters the joint velocity, so temp = 0 is not exactly deterministic)
    spread = lambda **k: torch.stack([run(s, **k)[:, 1, 0] for s in range(6)]).std(0).mean()
    assert spread(temp=0.2) < 0.7 * spread()
