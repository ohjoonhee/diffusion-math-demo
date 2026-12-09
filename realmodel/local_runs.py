"""The weighted average, made local: an illustration of one hypothesis for why a network does not copy.

The exact minimizer of the loss weighs every training photo by the distance of the whole noisy image
to it. Here every pixel weighs the photos by the distance in a P x P patch around that pixel only
(the same position in every photo; no translation equivariance), and averages that pixel of the photos.
P = 64 is the whole image, which is the exact minimizer. Smaller P is a simplified form of the local
score machine of Kamb and Ganguli (arXiv 2412.20292), with one patch size for all times.

Everything is at 64 x 64 (area-downsampled CelebA-HQ, photos and mirror images), with the DDPM's
schedule and a DDIM eta = 0 sampler.

Writes OUT/local.json, OUT/local.jpg (per patch size: a row of outputs and a row of their nearest
training photos) and OUT/local_src.png (per patch size: which photo has the largest weight at each pixel).

Usage: python local_runs.py DATA.npy OUT [--preflight] [--n 8] [--patches 5 11 23 64] [--steps 50]
"""
import argparse, colorsys, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("out"); p.add_argument("--preflight", action="store_true")
p.add_argument("--n", type=int, default=8); p.add_argument("--patches", type=int, nargs="+", default=[5, 11, 23, 64])
p.add_argument("--steps", type=int, default=50); p.add_argument("--seed0", type=int, default=2000); p.add_argument("--tile", type=int, default=128)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
dev = "cpu" if a.preflight else "cuda"
t0 = time.time()
log = lambda *s: print(*s, "| sec", round(time.time() - t0), flush=True)

R = 64
raw = np.load(a.data, mmap_mode="r")
NI = 128 if a.preflight else raw.shape[0]
X = torch.empty((NI, 3, R, R), dtype=torch.float32, device=dev)
for k in range(0, NI, 1000):
    c = torch.from_numpy(np.array(raw[k:min(k + 1000, NI)])).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    X[k:k + c.shape[0]] = F.interpolate(c, size=(R, R), mode="area")
Xf = X.flip(-1)
log("photos on", dev, tuple(X.shape))

N, S = (2, 3) if a.preflight else (a.n, a.steps)
abar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
ts = [999 - (1000 // S) * k for k in range(S)]
al = [float(abar[t]) for t in ts] + [1.0]


def guess(x, ab, P):
    """x (3, R, R). Returns the local weighted average (3, R, R) and, per pixel, the candidate with the largest weight."""
    a_, s2 = math.sqrt(ab), 1 - ab
    lg = []
    for q, back in ((x, False), (x.flip(-1), True)):
        d = ((q[None] - a_ * X) ** 2).sum(1)                        # (NI, R, R) squared error per pixel
        if P >= R:
            l = (-d.sum((1, 2)) / (2 * s2))[:, None, None].expand(NI, R, R)
        else:
            l = -F.avg_pool2d(d[:, None], P, 1, P // 2, count_include_pad=False)[:, 0] * (P * P) / (2 * s2)
        lg.append(l.flip(-1) if back else l)
    w = torch.cat(lg); w = (w - w.amax(0, keepdim=True)).exp_(); w = w / w.sum(0, keepdim=True)   # softmax over photos, then mirrors: (2 NI, R, R)
    x0 = (w[:NI, None] * X).sum(0) + (w[NI:, None] * Xf).sum(0)
    return x0, w.argmax(0)


def tile(v):
    im = F.interpolate(v.reshape(-1, 3, R, R), size=(a.tile, a.tile), mode="bicubic", align_corners=False).clamp(-1, 1)
    return ((im + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


rows, srcrows, out = [], [], {"res": R, "n": N, "steps": S, "patches": a.patches, "n_candidates": 2 * NI, "tile": a.tile, "runs": []}
ALLF = torch.cat([X, Xf]).reshape(2 * NI, -1)
for P in a.patches:
    finals, srcs = [], []
    for i in range(N):
        x = torch.randn(3, R, R, generator=torch.Generator("cpu").manual_seed(a.seed0 + i)).to(dev)
        for k in range(S):
            x0, src = guess(x, al[k], P)
            e = (x - math.sqrt(al[k]) * x0) / math.sqrt(1 - al[k])
            x = math.sqrt(al[k + 1]) * x0 + math.sqrt(1 - al[k + 1]) * e
        finals.append(x); srcs.append(src)
    Y = torch.stack(finals)                                         # (N, 3, R, R)
    d2 = torch.cdist(Y.reshape(N, -1), ALLF) ** 2 / (3 * R * R)     # (N, 2 NI) mean squared error
    rm, jn = d2.min(1)
    near = ALLF[jn].reshape(N, 3, R, R)
    nsrc = [int(s.unique().numel()) for s in srcs]
    big = [float((s == s.flatten().mode().values).float().mean()) for s in srcs]
    rows += [np.concatenate(list(tile(Y)), 1), np.concatenate(list(tile(near)), 1)]
    maps = []
    for s in srcs:                                                  # one colour per source photo, the largest regions first
        ids, cnt = s.unique(return_counts=True); order = ids[cnt.argsort(descending=True)].tolist()
        col = {j: colorsys.hsv_to_rgb((0.07 + 0.618 * r) % 1, 0.55 + 0.3 * ((r * 7) % 3) / 2, 1.0 - 0.35 * ((r * 5) % 4) / 3) for r, j in enumerate(order)}
        m = np.array([[col[int(v)] for v in row] for row in s.cpu().tolist()])
        maps.append(np.kron((m * 255).round().astype(np.uint8), np.ones((a.tile // R, a.tile // R, 1), np.uint8)))
    srcrows.append(np.concatenate(maps, 1))
    out["runs"].append({"patch": P, "rmse_to_nearest_photo": [float(v) for v in rm.sqrt()], "n_source_photos": nsrc, "share_of_largest_source": big})
    log("patch", P, "rmse to nearest photo", [round(float(v), 3) for v in rm.sqrt()], "sources", nsrc)
Image.fromarray(np.concatenate(rows, 0)).save(f"{a.out}/local.jpg", quality=88)
Image.fromarray(np.concatenate(srcrows, 0)).save(f"{a.out}/local_src.png")
# how far apart two different training photos are, on the same measure
k = min(NI, 2000); dd = torch.cdist(X[:k].reshape(k, -1), ALLF) ** 2 / (3 * R * R)
dd[torch.arange(k), torch.arange(k)] = 1e9
out["photo_rmse_to_nearest_other_photo_median"] = float(dd.min(1).values.sqrt().median())
out["elapsed_s"] = time.time() - t0
json.dump(out, open(f"{a.out}/local.json", "w"))
log("wrote", a.out, "(preflight)" if a.preflight else "")
