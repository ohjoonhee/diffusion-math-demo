"""The wall of votes: which training photos carry the weight of the exact minimizer, step by step.

For each of the first --n outcomes of copier_runs.py (same seeds, same DDIM run of the network), this
script keeps the full weight vector w over the 60,000 candidates (photos and mirrors) at every stop
of the page's timeline, picks the --cols x --rows candidates that keep weight longest (largest sum of
w over the stops), and writes

  OUT/wall.json          per outcome: N_eff and top weight at every stop, and for every stop one
                         byte per wall photo: 255 * sqrt(min(1, w * N_eff))   (base64)
  OUT/assets/wall_XX.jpg the wall's photos as one sprite; position 0 is the centre, later positions
                         lie further out, so the lit region contracts onto the photo that wins.

Usage: python wall_runs.py DATA.npy OUT [--preflight] [--n 12] [--cols 40] [--rows 15] [--tile 48]
"""
import argparse, base64, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("out"); p.add_argument("--preflight", action="store_true")
p.add_argument("--n", type=int, default=12); p.add_argument("--cols", type=int, default=40); p.add_argument("--rows", type=int, default=15)
p.add_argument("--tile", type=int, default=48); p.add_argument("--steps", type=int, default=100); p.add_argument("--seed0", type=int, default=1000)
p.add_argument("--dump", default="", help="also write what map_runs.py needs: the full weights, the network's guesses and the wall's photos")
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
log("photos on", dev, tuple(X.shape))


def flip(v):
    return v.reshape(-1, 3, 256, 256).flip(-1).reshape(v.shape[0], -1)


def weights(x, ab, topk=256):
    """Log-weights of the exact minimizer over photos then mirrors, (B, 2 NI) fp64; as exact() in copier_runs.py."""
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
N, COLS, ROWS = a.n, a.cols, a.rows
if a.preflight:
    N, S_run, STOPS, COLS, ROWS = 2, 3, [0, 1, 2], 8, 4
    abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    unet = None
else:
    from diffusers import DDPMPipeline
    pipe = DDPMPipeline.from_pretrained("google/ddpm-celebahq-256")
    unet = pipe.unet.to(dev).eval()
    abar = pipe.scheduler.alphas_cumprod.double()
    S_run = S
ts = [999 - (1000 // S) * k for k in range(S)]
al = [float(abar[t]) for t in ts] + [1.0]
K = COLS * ROWS

x = torch.stack([torch.randn(3, 256, 256, generator=torch.Generator("cpu").manual_seed(a.seed0 + i)) for i in range(N)]).to(dev).double()
W, X0N = [], []                                                     # per stop: log-weights (N, 2 NI) fp64 and the network's guess, on the CPU
for k in range(S_run):
    e = 0.7 * x if unet is None else unet(x.float(), torch.full((N,), ts[k], device=dev, dtype=torch.long)).sample.double()
    x0u = (x - math.sqrt(1 - al[k]) * e) / math.sqrt(al[k])
    if k in STOPS:
        W.append(weights(x, al[k]).cpu()); X0N.append(x0u.float().reshape(N, -1).cpu())
    x = math.sqrt(al[k + 1]) * x0u + math.sqrt(1 - al[k + 1]) * e
W = torch.stack(W); X0N = torch.stack(X0N)                          # (stops, N, 2 NI), (stops, N, D)
XN = x.reshape(N, -1)                                               # the network's final faces
mu = torch.zeros(D, dtype=torch.float64, device=dev)
for k in range(0, NI, 2000):
    mu += X[k:k + 2000].double().sum(0)
mu = mu / NI; mu = (mu + flip(mu[None])[0]) / 2                     # mean of photos and mirrors
SIZES = [8, 32] if a.preflight else [600, 6000]                     # nested random training sets, photos with their mirrors
perm = torch.from_numpy(np.random.default_rng(1).permutation(NI))
XS = {m: X[perm[:m // 2].to(dev)] for m in SIZES}


def tiles(v, size):
    im = F.interpolate(v.reshape(-1, 3, 256, 256).float(), size=(size, size), mode="area").clamp(-1, 1)
    return ((im + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
log("weights", tuple(W.shape))

# positions of the wall, the centre first
cx, cy = (COLS - 1) / 2, (ROWS - 1) / 2
rng = np.random.default_rng(0)
d = np.array([[math.hypot(c - cx, r - cy) for c in range(COLS)] for r in range(ROWS)]).reshape(-1) + rng.uniform(0, 1.2, K)
pos = np.argsort(d)                                                 # pos[rank] = cell index (row * COLS + col)

DUMP = {"wf": [], "keep": [], "win": []}
out = {"sizes": SIZES, "cols": COLS, "rows": ROWS, "tile": a.tile, "stops": STOPS, "ts": [ts[k] for k in STOPS], "n_candidates": 2 * NI, "outcomes": []}
for i in range(N):
    lw = W[:, i]; w = lw.exp()                                      # (stops, 2 NI)
    neff = torch.exp(-(w * lw).sum(1))
    keep = w.sum(0).topk(K).indices                                 # the candidates that keep weight longest, best first
    b = (w[:, keep] * neff[:, None]).clamp(0, 1).sqrt()             # (stops, K) brightness by rank
    DUMP["wf"].append((w[:, :NI] + w[:, NI:]).float().numpy()); DUMP["keep"].append(keep.numpy()); DUMP["win"].append(int(w[-1].argmax()))
    cells = torch.zeros((len(STOPS), K), dtype=torch.uint8)
    cells[:, torch.from_numpy(pos.copy())] = (255 * b).round().to(torch.uint8)
    sheet = np.zeros((ROWS * a.tile, COLS * a.tile, 3), np.uint8)
    for rank, j in enumerate(keep.tolist()):
        im = X[j % NI].reshape(1, 3, 256, 256)
        if j >= NI:
            im = im.flip(-1)
        t = ((F.interpolate(im, size=(a.tile, a.tile), mode="area").clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy()
        r, c = divmod(int(pos[rank]), COLS)
        sheet[r * a.tile:(r + 1) * a.tile, c * a.tile:(c + 1) * a.tile] = t
    name = f"wall_{i:02d}.jpg"
    Image.fromarray(sheet).save(f"{a.out}/assets/{name}", quality=80)
    # the map: the plane through the mean, the photo the exact answer ends on, and the network's final face
    j = int(w[-1].argmax()); xc = X[j % NI].double()
    if j >= NI:
        xc = flip(xc[None])[0]
    e1 = xc - mu; e1 = e1 / e1.norm(); e2 = XN[i] - mu; e2 = e2 - (e2 @ e1) * e1; e2 = e2 / e2.norm()
    E = torch.stack([e1, e2], 1); Ef = torch.stack([flip(e1[None])[0], flip(e2[None])[0]], 1); rD = math.sqrt(D)
    P = torch.cat([X[k:k + 4000] @ E.float() for k in range(0, NI, 4000)]).double() - (mu @ E)[None]
    Pm = torch.cat([X[k:k + 4000] @ Ef.float() for k in range(0, NI, 4000)]).double() - (mu @ E)[None]
    ALL = (torch.cat([P, Pm]) / rD).cpu()                           # (2 NI, 2), RMS units per pixel value
    xy = torch.zeros((K, 2), dtype=torch.float64); xy[torch.from_numpy(pos.copy())] = ALL[keep]
    path_exact = w @ ALL                                            # linear map: the average of the dots is the dot of the average
    path_net = (((X0N[:, i].to(dev).double() - mu[None]) @ E) / rD).cpu()
    r4 = lambda t: [[round(float(u), 4) for u in row] for row in t]
    mp = {"xy": r4(xy), "exact": r4(path_exact), "net": r4(path_net), "photo": r4(((xc - mu)[None] @ E / rD).cpu())[0], "netfinal": r4(((XN[i] - mu)[None] @ E / rD).cpu())[0]}
    # smaller training sets: the same noisy images, the weights renormalized over a random subset
    sub = {"neff": [], "top_w": []}; strip = []
    for m in SIZES:
        sb = perm[:m // 2]; ls = torch.log_softmax(lw[:, torch.cat([sb, sb + NI])], 1); ws = ls.exp()
        sub["neff"].append([float(v) for v in torch.exp(-(ws * ls).sum(1))]); sub["top_w"].append([float(v) for v in ws.max(1).values])
        g = ws[:, :m // 2].float().to(dev) @ XS[m] + flip(ws[:, m // 2:].float().to(dev) @ XS[m])
        strip.append(np.concatenate(list(tiles(g, 128)), 1))
    Image.fromarray(np.concatenate(strip, 0)).save(f"{a.out}/assets/sub_{i:02d}.jpg", quality=85)
    out["outcomes"].append({"map": mp, "sub": sub, "sub_sprite": f"sub_{i:02d}.jpg", "sprite": name, "winner_cell": int(pos[0]), "neff": [float(v) for v in neff], "top_w": [float(v) for v in w.max(1).values],
                            "share_on_wall": [float(v) for v in w[:, keep].sum(1)],
                            "cells": [base64.b64encode(cells[s].numpy().tobytes()).decode() for s in range(len(STOPS))]})
    log("outcome", i, "N_eff", [round(float(v), 1) for v in neff[::6]], "share of the vote on the wall", [round(float(v), 2) for v in w[:, keep].sum(1)[::6]])
if a.dump:                                                          # weights with each mirror folded onto its photo, (N, stops, NI)
    u8 = lambda v: ((v.reshape(-1, 3, 256, 256).clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    np.savez(a.dump, wf=np.stack(DUMP["wf"]), keep=np.stack(DUMP["keep"]), win=np.array(DUMP["win"]), pos=pos, ni=NI,
             x0n=u8(X0N.reshape(-1, D)).reshape(len(STOPS), N, 256, 256, 3), xn=u8(XN.float()))
out["elapsed_s"] = time.time() - t0
json.dump(out, open(f"{a.out}/wall.json", "w"))
log("wrote", a.out, "(preflight)" if a.preflight else "")
