"""The exact minimizer's own trajectory, from the same noise as the network (the red paths of the trajectory scene).

wall_runs.py asks the exact minimizer what it would answer at the network's noisy image. This script instead
lets the exact minimizer drive its own DDIM run (eta = 0, 100 steps) from the same 12 starting noises
(seeds seed0 + i, as copier_runs.py and wall_runs.py), and records at the page's 31 stops

  path     the weight-weighted centre of the photos on the floor (floor.bin from map_runs.py), with the exact
           pixel-space weights (a mirror's weight counts for its photo). It ends on one dot when the weights collapse.
  neff     N_eff = exp(entropy of w) over photos and mirrors
  top      the 16 heaviest photos at that stop, as (rank in this outcome's kept set, weight)
  cells    one byte per kept photo: 255 * sqrt(min(1, w * N_eff)), as wall_runs.py (base64)
  share    the total weight on the kept photos

and writes
  OUT/exact.json
  OUT/assets/exact_guess_XX.jpg   the exact minimizer's guess (the weighted average) at the 31 stops, 128 px tiles
  OUT/assets/exact_wall_XX.jpg    the kept photos (largest total weight over the stops), best first, 48 px tiles

Usage: python exact_runs.py DATA.npy FLOOR.bin OUT [--preflight] [--n 12] [--keep 600]
"""
import argparse, base64, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("floor"); p.add_argument("out"); p.add_argument("--preflight", action="store_true")
p.add_argument("--n", type=int, default=12); p.add_argument("--keep", type=int, default=600); p.add_argument("--cols", type=int, default=40)
p.add_argument("--tile", type=int, default=48); p.add_argument("--steps", type=int, default=100); p.add_argument("--seed0", type=int, default=1000)
a = p.parse_args()
os.makedirs(f"{a.out}/assets", exist_ok=True)
torch.set_grad_enabled(False)
dev = "cpu" if a.preflight else "cuda"
t0 = time.time()
log = lambda *s: print(*s, "| sec", round(time.time() - t0), flush=True)

raw = np.load(a.data, mmap_mode="r")
NI = 256 if a.preflight else raw.shape[0]
D = 3 * 256 * 256
X = torch.empty((NI, D), dtype=torch.float32, device=dev)
for k in range(0, NI, 1000):
    c = torch.from_numpy(np.array(raw[k:min(k + 1000, NI)])).to(dev)
    X[k:k + c.shape[0]] = (c.permute(0, 3, 1, 2).float() / 127.5 - 1).reshape(c.shape[0], -1)
n2 = torch.cat([(X[k:k + 2000].double() ** 2).sum(1) for k in range(0, NI, 2000)])
FL = np.fromfile(a.floor, dtype="<u2").astype(np.float64).reshape(-1, 2) / 65535 * 2 - 1
FL = FL[:NI]
log("photos on", dev, tuple(X.shape), "floor", FL.shape)


def flip(v):
    return v.reshape(-1, 3, 256, 256).flip(-1).reshape(v.shape[0], -1)


def weights(x, ab, topk=256):
    """Log-weights of the exact minimizer over photos then mirrors, (B, 2 NI) fp64; as weights() in wall_runs.py."""
    al, s2 = math.sqrt(ab), 1 - ab
    B = x.shape[0]
    q = torch.cat([x.reshape(B, -1), flip(x.reshape(B, -1))]).float()
    lg = (al * torch.cat([q @ X[k:k + 4000].T for k in range(0, NI, 4000)], 1).double() - 0.5 * ab * n2[None]) / s2
    idx = lg.topk(min(topk, NI), dim=1).indices
    qd = q.double()
    for b in range(2 * B):
        lg[b, idx[b]] = (al * (X[idx[b]].double() @ qd[b]) - 0.5 * ab * n2[idx[b]]) / s2
    return torch.log_softmax(torch.cat([lg[:B], lg[B:]], 1), 1)


S = a.steps
STOPS = [0, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28, 30, 34, 40, 50, 60, 70, 80, 90, 99]
N, K = a.n, min(a.keep, NI)
if a.preflight:
    N, S, STOPS, K = 2, 3, [0, 1, 2], 32
betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float32)       # google/ddpm-celebahq-256: linear schedule, as diffusers builds it
abar = torch.cumprod(1 - betas, 0).double()
ts = [999 - (1000 // a.steps) * k for k in range(S)]
al = [float(abar[t]) for t in ts] + [1.0]

x = torch.stack([torch.randn(3, 256, 256, generator=torch.Generator("cpu").manual_seed(a.seed0 + i)) for i in range(N)]).to(dev).double()
WF, NEFF, G = [], [], []                                            # per stop: folded weights (N, NI), N_eff (N,), guess tiles
for k in range(S):
    lw = weights(x, al[k]); w = lw.exp()
    x0 = (w[:, :NI].float() @ X + flip(w[:, NI:].float() @ X)).double().reshape(x.shape)
    if k in STOPS:
        WF.append((w[:, :NI] + w[:, NI:]).float().cpu()); NEFF.append(torch.exp(-(w * lw).sum(1)).cpu())
        im = F.interpolate(x0.reshape(-1, 3, 256, 256).float(), size=(128, 128), mode="area").clamp(-1, 1)
        G.append(((im + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
        log("step", k, "t", ts[k], "N_eff", [round(float(v), 1) for v in NEFF[-1][:6]])
    e = (x - math.sqrt(al[k]) * x0) / math.sqrt(1 - al[k])
    x = math.sqrt(al[k + 1]) * x0 + math.sqrt(1 - al[k + 1]) * e
WF = torch.stack(WF).numpy(); NEFF = torch.stack(NEFF).numpy()      # (stops, N, NI), (stops, N)
lwf = weights(x, 1.0 - 1e-6).exp()                                  # which photo (or mirror) the final image sits on
fin = lwf.argmax(1).cpu().numpy()
xf = x.float().reshape(N, -1)
rm = [float(((xf[i] - (X[fin[i] % NI] if fin[i] < NI else flip(X[fin[i] % NI][None])[0])) ** 2).mean().sqrt() / 2) for i in range(N)]
log("final photos", fin.tolist(), "rmse (0..1 scale)", [round(v, 5) for v in rm])

out = {"stops": STOPS, "ts": [ts[k] for k in STOPS], "keep": K, "cols": a.cols, "rows": math.ceil(K / a.cols), "tile": a.tile,
       "seed0": a.seed0, "steps": a.steps, "n_photos": NI, "outcomes": []}
r4 = lambda v: round(float(v), 4)
for i in range(N):
    w = WF[:, i].astype(np.float64); w = w / w.sum(1, keepdims=True)
    keep = np.argsort(-w.sum(0))[:K]
    path = w @ FL
    nf = NEFF[:, i]
    b = np.sqrt(np.clip(w[:, keep] * nf[:, None], 0, 1))
    cells = (255 * b).round().astype(np.uint8)
    top = []
    for s in range(len(STOPS)):
        o = np.argsort(-w[s, keep])[:16]
        top.append([[int(r), round(float(w[s, keep[r]]), 6)] for r in o])
    th = F.interpolate(X[torch.from_numpy(keep.copy()).to(dev)].reshape(-1, 3, 256, 256), size=(a.tile, a.tile), mode="area").clamp(-1, 1)
    th = ((th + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    rows = math.ceil(K / a.cols)
    sheet = np.zeros((rows * a.tile, a.cols * a.tile, 3), np.uint8)
    for r in range(K):
        sheet[(r // a.cols) * a.tile:(r // a.cols + 1) * a.tile, (r % a.cols) * a.tile:(r % a.cols + 1) * a.tile] = th[r]
    Image.fromarray(sheet).save(f"{a.out}/assets/exact_wall_{i:02d}.jpg", quality=82)
    Image.fromarray(np.concatenate([G[s][i] for s in range(len(STOPS))], 1)).save(f"{a.out}/assets/exact_guess_{i:02d}.jpg", quality=86)
    out["outcomes"].append({"path": [[r4(u), r4(v)] for u, v in path], "neff": [round(float(v), 3) for v in nf],
                            "share": [r4(v) for v in w[:, keep].sum(1)], "top": top,
                            "xy": [[r4(u), r4(v)] for u, v in FL[keep]], "keep": keep.tolist()[:64],
                            "cells": [base64.b64encode(cells[s].tobytes()).decode() for s in range(len(STOPS))],
                            "photo": int(fin[i] % NI), "mirrored": bool(fin[i] >= NI), "photo_xy": [r4(v) for v in FL[fin[i] % NI]],
                            "final_rmse": round(rm[i], 6), "sprite": f"exact_wall_{i:02d}.jpg", "guess": f"exact_guess_{i:02d}.jpg"})
    log("outcome", i, "photo", int(fin[i] % NI), "mirror", bool(fin[i] >= NI), "end", [r4(v) for v in path[-1]], "photo at", [r4(v) for v in FL[fin[i] % NI]])
out["elapsed_s"] = round(time.time() - t0, 1)
json.dump(out, open(f"{a.out}/exact.json", "w"))
log("wrote", a.out, "(preflight)" if a.preflight else "")
