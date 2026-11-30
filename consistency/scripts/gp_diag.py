"""GP diagnostics of the gradient conditioning (VarCM, DynVarCM) against the exact linear-Gaussian model.

Everything exact is computed in physical units from the generating scheme of the GP data
    x_{t+1} = M^{-1}(x_t + eps_t),  M = I + B  (B: anisotropic diffusion, kappa = 1/3),  eps_t ~ N(0, I),
with noise-free observations on tracks (see gp_exact_posterior.py). The notebooks call the functions below with
small torch closures (cells guarded by GP_DIAG); this module only uses numpy / scipy.

1. simulate_independent: a new trajectory with the same operator and observation tracks (no overlap with the
   training trajectory), for a leak-free evaluation.
2. ExactGP: window prior (block-tridiagonal precision), exact conditioning on the observed pixels, and the exact
   Tweedie denoiser D_s(x~) = E[x | y, x~ = x + s eps] obtained as the posterior mean with x~ as an extra observation
   of variance s^2 (one banded Cholesky per noise level).
3. Diagnostics (written as CSV by the notebooks):
   * tweedie_row: alignment of the jump to t'=0 with the exact denoising direction D_s(x~) - x~ (cosine, slope).
     A consistency map of the probability-flow ODE has slope ~1/2 at small s, a posterior-mean map 1.
   * transition_mean: exact mean of the smoothing transition E[x_{k+1} | x_k, y_{k+1:N}] (DynVarCM physical jumps).
   * Q_column: column of the model-error covariance of a transition, M^{-1} M^{-T} e_p (Doob h-transform kernel).
"""
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from gp_exact_posterior import diff_operator2, banded_chol_solver


# ----------------------------------------------------------------------------------------------- data
def obs_index(i, nx, ny):
    """Observed node indices at time index i (port of generate_obs_fast, SPDE/baseline_torch.ipynb)."""
    idx = []
    for j in range(ny):
        s1 = nx * (j - 1) + 20 + j + (20 * (i % nx))
        idx.extend(range(s1, s1 + 4))
        s2 = nx * (j - 1) + 20 - j - (20 * (i % nx))
        idx.extend(range(s2 - 4, s2))
    idx = np.array(idx)
    return np.unique(idx[(idx >= 0) & (idx < nx * ny)])


def load_operator(nc_path, kappa=1.0 / 3.0):
    import xarray as xr
    ds = xr.open_dataset(nc_path)
    ny, nx = ds["x"].shape[1:]
    H = [ds[k].values.astype(np.float64).ravel() for k in ("H11", "H22", "H12")]
    ds.close()
    B = diff_operator2(nx, ny, *H, kappa)
    M = (sp.identity(nx * ny, format="csr") + B).tocsr()
    return M, nx, ny, H


def simulate_independent(src, dst, T=300, burn=200, seed=2027):
    """Independent trajectory of the GP benchmark (same operator, same tracks), written atomically to dst."""
    if os.path.exists(dst):
        return dst
    import xarray as xr
    M, nx, ny, H = load_operator(src)
    lu = spla.splu(sp.csc_matrix(M))
    rng = np.random.default_rng(seed)
    N = nx * ny
    x = rng.standard_normal(N)
    X = np.empty((T, N))
    for i in range(burn + T):
        x = lu.solve(x + rng.standard_normal(N))
        if i >= burn:
            X[i - burn] = x
    Y = np.full_like(X, np.nan)
    for i in range(T):
        o = obs_index(i, nx, ny)
        Y[i, o] = X[i, o]
    dims = ["time", "lat", "lon"]
    ds = xr.Dataset({"x": (dims, X.reshape(T, ny, nx)), "y": (dims, Y.reshape(T, ny, nx)),
                     "OI": (dims, np.zeros((T, ny, nx))),
                     **{k: (["lat", "lon"], h.reshape(ny, nx)) for k, h in zip(("H11", "H22", "H12"), H)}},
                    attrs={"description": f"independent GP trajectory (seed {seed}, burn-in {burn}), same operator "
                                          f"and observation tracks as {os.path.basename(src)}"})
    tmp = dst + f".tmp{os.getpid()}"
    ds.to_netcdf(tmp)
    os.replace(tmp, dst)
    return dst


# ------------------------------------------------------------------------------------------- exact model
def _window_precision(M, nt, s2=1.0):
    """Block-tridiagonal precision of nt consecutive states, stationary start: diag(M^T M, M^T M + I, ..., M^T M)."""
    N = M.shape[0]
    I = sp.identity(N, format="csr")
    MtM = (M.T @ M).tocsr()
    blocks = [[None] * nt for _ in range(nt)]
    for k in range(nt):
        blocks[k][k] = MtM + I if 0 < k < nt - 1 else MtM
        if k + 1 < nt:
            blocks[k][k + 1] = -M          # cross term of |M x_{k+1} - x_k|^2
            blocks[k + 1][k] = -M.T
    return (sp.bmat(blocks, format="csr") / s2).tocsr()


def _space_major(N, nt):
    """perm[j] = time-major index of the j-th space-major unknown (node, frame) -> banded window precision."""
    return (np.arange(nt)[None, :] * N + np.arange(N)[:, None]).ravel()


class ExactGP:
    """Exact posterior quantities on windows of nt frames (physical units, prior mean 0)."""

    def __init__(self, nc_path, nt=5):
        self.M, self.nx, self.ny, _ = load_operator(nc_path)
        self.N = self.nx * self.ny
        self.nt = nt
        self.lu = spla.splu(sp.csc_matrix(self.M))
        self.luT = spla.splu(sp.csc_matrix(self.M.T))
        self._Q = {}

    def Q(self, nt, first="stationary"):
        """Space-major window precision. first='stationary': x_0 from the stationary law;
        first='given': x_0 is known (transition), the first block is the linear term only (returned separately)."""
        key = (nt, first)
        if key not in self._Q:
            Q = _window_precision(self.M, nt)
            if first == "given":   # frames 1..nt-1 given x_0: drop frame 0, the next block loses the +I of x_0's prior
                N = self.N
                Q = Q[N:, N:].tocsr()
            p = _space_major(self.N, Q.shape[0] // self.N)
            self._Q[key] = (Q[p][:, p].tocsr(), p)
        return self._Q[key]

    # -- window posterior, optionally with a pseudo-observation x~ = x + s eps on given frames (Tweedie)
    def posterior_mean(self, y_win, xt=None, s=None, frames=None, b_extra=None, first="stationary"):
        """y_win: (nt, N) with NaN; xt: (nt, N) noisy state (pseudo-obs of variance s^2 on `frames`).
        b_extra: (nt, N) linear term (e.g. M^T x_k for a transition). Returns the (nt, N) mean (time-major)."""
        nt = y_win.shape[0]
        Q, p = self.Q(nt, first)
        yv = y_win.ravel()[p]
        o = np.isfinite(yv); u = ~o
        A = Q[u][:, u]
        b = -(Q[u][:, o] @ yv[o])
        if b_extra is not None:
            b = b + b_extra.ravel()[p][u]
        if xt is not None:
            w = np.zeros(nt * self.N)
            fr = range(nt) if frames is None else frames
            for k in fr:
                w[k * self.N:(k + 1) * self.N] = 1.0 / s ** 2
            w = w[p][u]
            A = (A + sp.diags(w)).tocsr()
            b = b + w * xt.ravel()[p][u]
        mean = np.empty(nt * self.N)
        mean[o] = yv[o]
        mean[u] = banded_chol_solver(A)(b)
        out = np.empty_like(mean); out[p] = mean
        return out.reshape(nt, self.N)

    def filter_denoiser(self, y0, xt0, s):
        """E[x_0 | y_0, x~_0]: stationary prior of a single frame (precision M^T M - I), frame-0 observations only."""
        P = (self.M.T @ self.M - sp.identity(self.N)).tocsr()
        o = np.isfinite(y0); u = ~o
        A = (P[u][:, u] + sp.identity(int(u.sum())) / s ** 2).tocsr()
        b = -(P[u][:, o] @ y0[o]) + xt0[u] / s ** 2
        m = np.empty(self.N); m[o] = y0[o]; m[u] = banded_chol_solver(A)(b)
        return m

    def transition_mean(self, x_k, y_future):
        """E[x_{k+1:N} | x_k, y_{k+1:N}] (smoothing transition), (nf, N)."""
        return self._transition(x_k, y_future)

    def _transition(self, x_k, y_future):
        nf = y_future.shape[0]
        Q, p = self.Q(nf + 1, "given")
        b = np.zeros((nf, self.N)); b[0] = self.M.T @ x_k
        yv = y_future.ravel()[p]
        o = np.isfinite(yv); u = ~o
        rhs = -(Q[u][:, o] @ yv[o]) + b.ravel()[p][u]
        mean = np.empty(nf * self.N); mean[o] = yv[o]; mean[u] = banded_chol_solver(Q[u][:, u].tocsr())(rhs)
        out = np.empty_like(mean); out[p] = mean
        return out.reshape(nf, self.N)

    def forecast(self, x_k):
        return self.lu.solve(x_k)

    def Q_column(self, j):
        """Column j of the transition error covariance M^{-1} M^{-T}."""
        e = np.zeros(self.N); e[j] = 1.0
        return self.lu.solve(self.luT.solve(e))

    def prior_window_samples(self, n, nt, rng, burn=100):
        out = np.empty((n, nt, self.N))
        for m in range(n):
            x = np.zeros(self.N)
            for _ in range(burn):
                x = self.lu.solve(x + rng.standard_normal(self.N))
            for k in range(nt):
                if k:
                    x = self.lu.solve(x + rng.standard_normal(self.N))
                out[m, k] = x
        return out

    def posterior_samples(self, y_win, prior):
        """Exact samples by conditioning prior samples (Matheron): x_post = m(y) + x_pr - m(H x_pr).
        One factorisation per window (same observation pattern for all samples)."""
        nt = y_win.shape[0]
        Q, p = self.Q(nt)
        yv = y_win.ravel()[p]
        o = np.isfinite(yv); u = ~o
        solve = banded_chol_solver(Q[u][:, u].tocsr())
        Quo = Q[u][:, o].tocsr()

        def mean(vals_o):
            m = np.empty(nt * self.N); m[o] = vals_o; m[u] = solve(-(Quo @ vals_o))
            out = np.empty_like(m); out[p] = m
            return out.reshape(nt, self.N)
        m = mean(yv[o])
        out = [m + xp - mean(xp.ravel()[p][o]) for xp in prior]
        return np.stack(out), m

# ------------------------------------------------------------------------------------------- metrics
def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def tweedie_row(r, d, extra=None):
    """r: model jump residual, d: exact denoising direction (same pixels, 1-D). cos, slope <r,d>/<d,d>, rel. error."""
    row = dict(cos=_cos(r, d), slope=float(r @ d / max(d @ d, 1e-30)),
               rel_err=float(np.linalg.norm(r - d) / max(np.linalg.norm(d), 1e-30)),
               norm_r=float(np.linalg.norm(r) / np.sqrt(r.size)), norm_d=float(np.linalg.norm(d) / np.sqrt(d.size)))
    if extra:
        row.update(extra)
    return row


def field_corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return _cos(a.ravel(), b.ravel())


def write_rows(path, rows):
    import csv
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[gp_diag] {len(rows)} rows -> {path}", flush=True)


def summarise(rows, by, cols):
    """Mean of `cols` grouped by the tuple of keys `by` (printed and returned)."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    out = []
    for g, rs in groups.items():
        out.append({**dict(zip(by, g)), **{c: float(np.nanmean([r[c] for r in rs])) for c in cols}, "n": len(rs)})
    for o in out:
        print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in o.items()), flush=True)
    return out
