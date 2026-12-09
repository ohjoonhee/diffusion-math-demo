"""Does a Gaussian model with the samples' own covariance predict the real DDPM's memory?

For Gaussian data N(0, V) and an exact denoiser, one DDIM-eta step is linear, so the memory of
every direction can be computed exactly on the run's own grid. This script compares that
prediction, per principal component of the generated faces, with the memory measured in the run.

Usage: python gauss_check.py RUN_DIR  ->  RUN_DIR/gauss_check.json
"""
import json
import math
import sys

import numpy as np

run = sys.argv[1]
cfg = json.load(open(f"{run}/config.json"))
rep = json.load(open(f"{run}/report.json"))
law = np.load(f"{run}/law.npz")["final64"].astype(np.float32)          # (2, n, 3, 64, 64)
mem = np.load(f"{run}/memory.npz")["final64"].astype(np.float32)       # (n_sched, m, 3, 64, 64)
n, m = law.shape[1], mem.shape[1]
f0, f1 = law[0].reshape(n, -1), law[1].reshape(n, -1)
fm = mem.reshape(mem.shape[0], m, -1)

# grid: abar at t = 999, 989, ..., 9, then 1
S = cfg["steps"]
betas = np.linspace(1e-4, 0.02, 1000, dtype=np.float64)
abar = np.cumprod(1 - betas)
ts = [999 - k * (1000 // S) for k in range(S)]
a = np.array([abar[t] for t in ts] + [1.0])

metas = [float(e) for e in cfg["mem_etas"].split(",")]
W = cfg["windows"]
wins = [(round(S * w / W), round(S * (w + 1) / W)) for w in range(W)]
scheds = {f"eta={e}": np.full(S, e) for e in metas}
for lo, hi in wins:
    s = np.zeros(S)
    s[lo:hi] = 1.0
    scheds[f"window {lo}-{hi}"] = s
names = list(scheds)
runs = {nm: fm[i] for i, nm in enumerate(names)}
runs["eta=1.0"] = f1[:m]
scheds["eta=1.0"] = np.ones(S)
ref = f0[:m]

# PCA of all generated faces (ODE and SDE pooled), in the 64x64 space the run saved.
X = np.concatenate([f0, f1])
mu = X.mean(0)
_, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
var64 = sv ** 2 / (X.shape[0] - 1)
# A 64x64 pixel is the mean of 4x4 model pixels, so unit noise in the model has variance 1/16 here:
# in noise units, the variance of component k is 16 * var64[k].
lam = 16.0 * var64


def gauss_memory(V, etas):
    """Exact memory of direction with data variance V (vector) under a per-step eta schedule."""
    V = np.asarray(V, dtype=np.float64)
    g_eta = np.ones_like(V)   # coefficient of x_T in the eta run
    g_ode = np.ones_like(V)   # coefficient of x_T in the ODE run
    noise = np.zeros_like(V)  # variance of the eta run's kick part
    for k in range(S):
        at, as_ = a[k], a[k + 1]
        def step(eta):
            sig = eta * math.sqrt((1 - as_) / (1 - at)) * math.sqrt(max(0.0, 1 - at / as_))  # as in omega_runs.py
            c0 = math.sqrt(at) * V / (at * V + 1 - at)                 # x0_hat = c0 * x
            ce = (1 - math.sqrt(at) * c0) / math.sqrt(1 - at)          # eps_hat = ce * x
            g = math.sqrt(as_) * c0 + math.sqrt(max(0.0, 1 - as_ - sig ** 2)) * ce
            return g, sig
        g, sig = step(float(etas[k]))
        g0, _ = step(0.0)
        g_eta, noise = g_eta * g, noise * g ** 2 + sig ** 2
        g_ode = g_ode * g0
    var_eta = g_eta ** 2 + noise
    var_ode = g_ode ** 2
    d2 = (g_eta - g_ode) ** 2 + noise
    return 1 - d2 / (var_eta + var_ode), var_eta, var_ode


def measured(f, f_ref, P):
    """Per-component memory (all-pairs denominator) of run f against the ODE run f_ref."""
    p, q = (f - mu) @ P, (f_ref - mu) @ P
    d2 = ((p - q) ** 2).mean(0)
    den = (p ** 2).mean(0) - 2 * p.mean(0) * q.mean(0) + (q ** 2).mean(0)
    return d2, den


bands = [(0, 1), (1, 4), (4, 16), (16, 64), (64, 256), (256, X.shape[0] - 1)]
P = Vt[: X.shape[0] - 1].T
out = dict(lam_top=[float(x) for x in lam[:8]], var_frac_bands=[], bands=[f"PC {lo + 1}-{hi}" for lo, hi in bands], rows=[])
tot = var64[: X.shape[0] - 1].sum()
out["var_frac_bands"] = [float(var64[lo:hi].sum() / tot) for lo, hi in bands]
out["lam_bands"] = [[float(lam[lo]), float(lam[hi - 1])] for lo, hi in bands]
for nm in list(scheds):
    d2, den = measured(runs[nm], ref, P)
    mg, ve, vo = gauss_memory(lam[: X.shape[0] - 1], scheds[nm])
    # predicted band memory weights directions by the predicted pair distance, as the metric does
    pred_d2 = (1 - mg) * (ve + vo)
    pred_den = ve + vo
    row = dict(schedule=nm,
               measured_total=float(1 - d2.sum() / den.sum()),
               gauss_total=float(1 - pred_d2.sum() / pred_den.sum()),
               measured_bands=[float(1 - d2[lo:hi].sum() / den[lo:hi].sum()) for lo, hi in bands],
               gauss_bands=[float(1 - pred_d2[lo:hi].sum() / pred_den[lo:hi].sum()) for lo, hi in bands])
    out["rows"].append(row)
    print(f"{nm:16s} measured {row['measured_total']:.3f}  gauss {row['gauss_total']:.3f} | " +
          "  ".join(f"{x:.2f}/{y:.2f}" for x, y in zip(row["measured_bands"], row["gauss_bands"])))
print("bands", out["bands"])
print("var share", [round(x, 3) for x in out["var_frac_bands"]])
print("lam (noise units) band ends", [[round(x, 2) for x in b] for b in out["lam_bands"]])
print("report memory", [round(r["memory"], 3) for r in rep["memory"]["eta_curve"]])
json.dump(out, open(f"{run}/gauss_check.json", "w"), indent=1)
