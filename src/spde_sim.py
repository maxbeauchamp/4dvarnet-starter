"""Simulator of the GP (SPDE) benchmark: the generating scheme of SPDE_diffusion_dataset_1.nc.

    x_{t+1} = M^{-1}(x_t + eps_t),  M = I + B,  eps_t ~ N(0, I),
B the anisotropic diffusion operator (kappa = 1/3, diffusion tensor H11/H22/H12 of the file), observed without noise
on the tracks of generate_obs_fast (SPDE/baseline_torch.ipynb). Same numbering as the file: node n = (lat, lon) in
C order, x index n % nx. Used to train on fresh trajectories (SPDESimDataModule) and for independent test sets.
"""
from __future__ import annotations

import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def diff_operator2(nx, ny, H11, H22, H12, kappa, dx=1.0, dy=1.0):
    """Port of diff_operator2 (SPDE/baseline_torch.ipynb), H indexed by node."""
    N = nx * ny
    n = np.arange(N)
    hc = H12 + H12
    r, c, v = [], [], []

    def add(sel, off, val):
        r.append(n[sel]); c.append(n[sel] + off); v.append(val[sel])
    right = (n + 1) % nx != 0; left = n % nx != 0
    top = n < (ny - 1) * nx;   bot = n >= nx
    add(right, 1, -H11 / dx**2); add(left, -1, -H11 / dx**2)
    add(top, nx, -H22 / dx**2);  add(bot, -nx, -H22 / dx**2)
    add(right & top, nx + 1, hc / (4 * dx * dy));  add(left & top, nx - 1, -hc / (4 * dx * dy))
    add(right & bot, -nx + 1, -hc / (4 * dx * dy)); add(left & bot, -nx - 1, hc / (4 * dx * dy))
    r.append(n); c.append(n); v.append(kappa**2 + 2 * (H11 / dx**2 + H22 / dy**2))
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N))


def obs_index(i, nx, ny):
    """Observed node indices at time index i (port of generate_obs_fast)."""
    idx = []
    for j in range(ny):
        s1 = nx * (j - 1) + 20 + j + (20 * (i % nx))
        idx.extend(range(s1, s1 + 4))
        s2 = nx * (j - 1) + 20 - j - (20 * (i % nx))
        idx.extend(range(s2 - 4, s2))
    idx = np.array(idx)
    return np.unique(idx[(idx >= 0) & (idx < nx * ny)])


class SPDESimulator:
    def __init__(self, src_nc: str, kappa: float = 1.0 / 3.0):
        import xarray as xr
        ds = xr.open_dataset(src_nc)
        self.ny, self.nx = ds["x"].shape[1:]
        self.H = [ds[k].values.astype(np.float64).ravel() for k in ("H11", "H22", "H12")]
        ds.close()
        self.N = self.nx * self.ny
        M = sp.identity(self.N, format="csr") + diff_operator2(self.nx, self.ny, *self.H, kappa)
        self.lu = spla.splu(sp.csc_matrix(M))

    def trajectory(self, T: int, seed: int, burn: int = 200):
        """(x, y) of shape (T, ny, nx); same random stream as consistency/scripts/gp_diag.simulate_independent."""
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(self.N)
        X = np.empty((T, self.N))
        for i in range(burn + T):
            x = self.lu.solve(x + rng.standard_normal(self.N))
            if i >= burn:
                X[i - burn] = x
        Y = np.full_like(X, np.nan)
        for i in range(T):
            o = obs_index(i, self.nx, self.ny)
            Y[i, o] = X[i, o]
        return X.reshape(T, self.ny, self.nx), Y.reshape(T, self.ny, self.nx)

    def write(self, dst: str, T: int = 300, seed: int = 2027, burn: int = 200) -> str:
        """Independent trajectory written atomically as a NetCDF with the layout of the benchmark file."""
        if os.path.exists(dst):
            return dst
        import xarray as xr
        X, Y = self.trajectory(T, seed, burn)
        dims = ["time", "lat", "lon"]
        ds = xr.Dataset({"x": (dims, X), "y": (dims, Y), "OI": (dims, np.zeros_like(X)),
                         **{k: (["lat", "lon"], h.reshape(self.ny, self.nx))
                            for k, h in zip(("H11", "H22", "H12"), self.H)}},
                        attrs={"description": f"independent GP trajectory (seed {seed}, burn-in {burn})"})
        tmp = dst + f".tmp{os.getpid()}"
        ds.to_netcdf(tmp)
        os.replace(tmp, dst)
        return dst
