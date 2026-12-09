"""The exact minimizer of the DDPM loss on the training set, against the trained U-Net.

The denoising loss on N training photos x_i has a closed-form minimizer (the posterior mean under
the empirical data distribution):

    x0*(x_t) = sum_i w_i x_i,   w = softmax_i( (alpha x_t . x_i - alpha^2 |x_i|^2 / 2) / sigma^2 ),

over the photos and their mirror images (the model was trained with random flips). This script
evaluates it next to google/ddpm-celebahq-256 and next to the Gaussian (linear) denoiser that
uses only the mean and covariance of the photos:

  hero    at every step of the U-Net's own DDIM (eta=0) trajectory: the U-Net's guess, the exact
          minimizer's guess at the same x_t, and N_eff = exp(entropy of w), the number of photos
          that still carry weight.
  copy    the same DDIM sampler driven by the exact minimizer, from the same x_T.
  ghost   the same sampler driven by the Gaussian denoiser, from the same x_T.
  finals  nearest training photos of every output, ranks, and 64x64 copies for later comparison.

Usage: python copier_runs.py DATA.npy OUT [--preflight] [--n 128] [--show 24]
DATA.npy: uint8 array (N, 256, 256, 3) of the training photos (see prep_data.py).
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("out"); p.add_argument("--preflight", action="store_true")
p.add_argument("--n", type=int, default=128); p.add_argument("--show", type=int, default=24)
p.add_argument("--batch", type=int, default=16); p.add_argument("--steps", type=int, default=100)
p.add_argument("--seed0", type=int, default=1000)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
dev = "cpu" if a.preflight else "cuda"
t0 = time.time()
log = lambda *s: print(*s, "| sec", round(time.time() - t0), flush=True)

raw = np.load(a.data, mmap_mode="r")
NI = 256 if a.preflight else raw.shape[0]
D = 3 * 256 * 256
X = torch.empty((NI, D), dtype=torch.float32, device=dev)          # CHW order, [-1, 1]
for k in range(0, NI, 1000):
    c = torch.from_numpy(np.array(raw[k:min(k + 1000, NI)])).to(dev)
    X[k:k + c.shape[0]] = (c.permute(0, 3, 1, 2).float() / 127.5 - 1).reshape(c.shape[0], -1)
n2 = torch.cat([(X[k:k + 2000].double() ** 2).sum(1) for k in range(0, NI, 2000)])   # |x_i|^2 in fp64
mu = torch.stack([X[k:k + 2000].double().sum(0) for k in range(0, NI, 2000)]).sum(0) / NI
mu32 = mu.float()
log("photos on", dev, tuple(X.shape))


def flip(v):
    return v.reshape(-1, 3, 256, 256).flip(-1).reshape(v.shape[0], -1)


def dots(q):                                                        # (B, D) fp32 -> (B, NI) fp64
    return torch.cat([q @ X[k:k + 4000].T for k in range(0, NI, 4000)], 1).double()


def exact(x, ab, topk=256):
    """Exact minimizer at state x (B,3,256,256, fp64), alpha-bar ab.
    Returns x0*, N_eff, top weight, top photo index, whether the top photo is mirrored."""
    al, s2 = math.sqrt(ab), 1 - ab
    B = x.shape[0]
    q = torch.cat([x.reshape(B, -1), flip(x.reshape(B, -1))]).float()   # plain, then mirrored: flip(x).x_i = x.flip(x_i)
    lg = (al * dots(q) - 0.5 * ab * n2[None]) / s2
    k = min(topk, NI)                                               # redo the leading candidates in fp64
    idx = lg.topk(k, dim=1).indices
    qd = q.double()
    for b in range(2 * B):
        lg[b, idx[b]] = (al * (X[idx[b]].double() @ qd[b]) - 0.5 * ab * n2[idx[b]]) / s2
    lg = torch.cat([lg[:B], lg[B:]], 1)                             # (B, 2 NI): photos, then mirrors
    w = torch.softmax(lg, 1)
    H = -(w * torch.log(w.clamp_min(1e-300))).sum(1)
    wf = w.float()
    m = wf[:, :NI] @ X + flip(wf[:, NI:] @ X)
    top = w.max(1)
    return (m.double().reshape(B, 3, 256, 256), torch.exp(H).cpu().numpy(), top.values.cpu().numpy(),
            (top.indices % NI).cpu().numpy(), (top.indices >= NI).cpu().numpy())


# Gaussian denoiser from the photos' mean and covariance S = Xc^T Xc / N (Xc = X - mu):
#   x0_G = mu + S (S + s I)^-1 (x/alpha - mu),  s = sigma^2/alpha^2
#        = mu + Xc^T V diag(1 / (N (lam_k + s))) V^T Xc (x/alpha - mu),   Xc Xc^T = V diag(N lam) V^T.
gauss_ok = True
try:
    Xmu = torch.cat([X[k:k + 4000] @ mu32 for k in range(0, NI, 4000)])
    G = torch.empty((NI, NI), dtype=torch.float32, device=dev)
    for k in range(0, NI, 2000):
        G[k:k + 2000] = X[k:k + 2000] @ X.T
    G -= Xmu[:, None]; G -= Xmu[None, :]; G += float(mu32 @ mu32)
    G = 0.5 * (G + G.T)
    ev, V = torch.linalg.eigh(G)
    del G
    lam = (ev.clamp_min(0) / NI).double()
    log("covariance spectrum: top eigenvalues", [round(float(v), 1) for v in lam.flip(0)[:6]], "trace", round(float(lam.sum()), 1))
except Exception as e:                                              # the page can live without this rung
    gauss_ok = False
    log("Gaussian rung skipped:", repr(e)[:200])
if dev == "cuda":
    torch.cuda.empty_cache()


def gauss(x, ab):
    al, s = math.sqrt(ab), (1 - ab) / ab
    B = x.shape[0]
    y = (x.reshape(B, -1) / al - mu[None]).float()                  # (B, D)
    c = torch.cat([y @ X[k:k + 4000].T for k in range(0, NI, 4000)], 1) - (y @ mu32)[:, None]   # (B, NI) = (Xc y)^T
    co = ((c @ V).double() / (NI * (lam + s))[None]).float() @ V.T  # (B, NI) weights on centred photos
    m = co @ X - co.sum(1, keepdim=True) * mu32[None]
    return (mu[None] + m.double()).reshape(B, 3, 256, 256)


from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("google/ddpm-celebahq-256")
unet = pipe.unet.to(dev).eval()
abar = pipe.scheduler.alphas_cumprod.double()
S = a.steps
ts = [999 - (1000 // S) * k for k in range(S)]
al = [float(abar[t]) for t in ts] + [1.0]
N = 3 if a.preflight else a.n
SHOW = min(a.show, N)
STOPS = [0, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28, 30, 34, 40, 50, 60, 70, 80, 90, 99]
if a.preflight:
    S_run, STOPS = 3, [0, 1, 2]
else:
    S_run = S


def eps_of(i):
    return torch.randn(3, 256, 256, generator=torch.Generator("cpu").manual_seed(a.seed0 + i))


def tile(x, s):
    y = F.interpolate(x.float().clamp(-1, 1), size=(s, s), mode="area")
    return ((y + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def low(x, s):
    return F.interpolate(x.float().reshape(-1, 3, 256, 256).clamp(-1, 1), size=(s, s), mode="area").reshape(x.shape[0], -1)


def rm(u, v, s=None):
    if s:
        u, v = low(u, s), low(v, s)
    return (u.reshape(u.shape[0], -1) - v.reshape(v.shape[0], -1)).pow(2).mean(1).sqrt().cpu().numpy()


TG, TX = 128, 64                                                    # tile sizes: guesses, noisy state
per = {k: np.zeros((S_run, N), np.float32) for k in
       ("neff", "top_w", "neff_own", "u_e", "u_e32", "u_g32", "e_g32")}
top_i = np.zeros((S_run, N), np.int32); top_i_own = np.zeros((S_run, N), np.int32); top_f_own = np.zeros((S_run, N), bool)
pics = {i: {"xt": [], "unet": [], "exact": []} for i in range(SHOW)}
fin = {k: [] for k in ("unet", "copy", "ghost")}
for b0 in range(0, N, a.batch):
    ids = list(range(b0, min(b0 + a.batch, N)))
    B = len(ids)
    x = torch.stack([eps_of(i) for i in ids]).to(dev).double()
    xe, xg = x.clone(), x.clone()
    for k in range(S_run):
        t = ts[k]
        e = 0.7 * x if a.preflight else unet(x.float(), torch.full((B,), t, device=dev, dtype=torch.long)).sample.double()
        x0u = (x - math.sqrt(1 - al[k]) * e) / math.sqrt(al[k])
        x0s, ne, tw, ti, tf = exact(x, al[k])                       # exact minimizer at the U-Net's state
        x0e, ne2, tw2, ti2, tf2 = exact(xe, al[k])                  # ... and on its own trajectory
        sl = np.s_[k, ids[0]:ids[0] + B]
        per["neff"][sl], per["top_w"][sl], per["neff_own"][sl] = ne, tw, ne2
        top_i[sl], top_i_own[sl], top_f_own[sl] = ti, ti2, tf2
        per["u_e"][sl], per["u_e32"][sl] = rm(x0u, x0s), rm(x0u, x0s, 32)
        if gauss_ok:
            x0ga = gauss(x, al[k]); x0g = gauss(xg, al[k])
            per["u_g32"][sl], per["e_g32"][sl] = rm(x0u, x0ga, 32), rm(x0s, x0ga, 32)
        if k in STOPS:
            for j, i in enumerate(ids):
                if i < SHOW:
                    pics[i]["xt"].append(tile(x[j:j + 1], TX)[0]); pics[i]["unet"].append(tile(x0u[j:j + 1], TG)[0])
                    pics[i]["exact"].append(tile(x0s[j:j + 1], TG)[0])
        nxt = lambda xx, x0: math.sqrt(al[k + 1]) * x0 + math.sqrt(1 - al[k + 1]) * (xx - math.sqrt(al[k]) * x0) / math.sqrt(1 - al[k])
        x = math.sqrt(al[k + 1]) * x0u + math.sqrt(1 - al[k + 1]) * e
        xe = nxt(xe, x0e)
        if gauss_ok:
            xg = nxt(xg, x0g)
    fin["unet"].append(x.float().cpu()); fin["copy"].append(xe.float().cpu()); fin["ghost"].append(xg.float().cpu())
    log("batch", b0, "done; N_eff median by step", [round(float(np.median(per["neff"][k, :b0 + B])), 1) for k in range(0, S_run, max(1, S_run // 10))])
fin = {k: torch.cat(v) for k, v in fin.items()}
del unet
if dev == "cuda":
    torch.cuda.empty_cache()

# ---- nearest training photos (64x64 RMSE, photos and mirrors) ----
Xl = torch.cat([low(X[k:k + 2000], 64) for k in range(0, NI, 2000)])
sq = math.sqrt(Xl.shape[1])


def nn(v):                                                          # (n,3,256,256) -> distances (n, 2 NI)
    v = v.to(dev)
    return torch.cat([torch.cdist(low(v, 64), Xl), torch.cdist(low(v.flip(-1), 64), Xl)], 1) / sq


du, de = nn(fin["unet"]), nn(fin["copy"])
col = torch.tensor([int(top_i_own[-1, i]) + (NI if top_f_own[-1, i] else 0) for i in range(N)], device=dev)
ar = torch.arange(N, device=dev)
rank = ((du < du[ar, col][:, None]).sum(1) + 1).cpu().numpy()
# how far is a training photo from the nearest OTHER training photo? (leave itself and its mirror out)
sel = torch.from_numpy(np.random.default_rng(3).choice(NI, size=min(256, NI), replace=False)).to(dev)
dd = torch.cat([torch.cdist(Xl[sel], Xl), torch.cdist(Xl[sel].reshape(-1, 3, 64, 64).flip(-1).reshape(len(sel), -1), Xl)], 1) / sq
dd[torch.arange(len(sel), device=dev), sel] = 9.0; dd[torch.arange(len(sel), device=dev), sel + NI] = 9.0
q = lambda v, f: float(np.quantile(np.asarray(v, dtype=np.float64), f))
med = lambda v: q(v, 0.5)


def photo(j):
    j = int(j)
    im = X[j % NI].reshape(3, 256, 256)
    return im.flip(-1) if j >= NI else im


rep = {
    "model": "google/ddpm-celebahq-256", "n": N, "n_show": SHOW, "n_photos": NI, "n_with_mirrors": 2 * NI, "steps": S,
    "ts": ts[:S_run], "lam": [0.5 * math.log(al[k] / (1 - al[k])) for k in range(S_run)], "stops": STOPS, "tile": TG, "tile_xt": TX,
    "gauss": gauss_ok,
    "neff_median": [med(per["neff"][k]) for k in range(S_run)], "neff_q10": [q(per["neff"][k], 0.1) for k in range(S_run)],
    "neff_q90": [q(per["neff"][k], 0.9) for k in range(S_run)],
    "neff_own_median": [med(per["neff_own"][k]) for k in range(S_run)],
    "top_w_median": [med(per["top_w"][k]) for k in range(S_run)],
    "rmse_unet_exact": [med(per["u_e"][k]) for k in range(S_run)], "rmse32_unet_exact": [med(per["u_e32"][k]) for k in range(S_run)],
    "rmse32_unet_gauss": [med(per["u_g32"][k]) for k in range(S_run)], "rmse32_exact_gauss": [med(per["e_g32"][k]) for k in range(S_run)],
    "show": {"neff": per["neff"][:, :SHOW].T.round(3).tolist(), "top_w": per["top_w"][:, :SHOW].T.round(4).tolist()},
    "first_step_neff_below": {str(th): [int(np.argmax(per["neff"][:, i] < th)) if (per["neff"][:, i] < th).any() else -1 for i in range(N)] for th in (2, 1.1)},
    "final": {
        "copy_rmse64_to_its_photo": [round(float(v), 4) for v in de[ar, col].cpu().numpy()],
        "copy_is_a_photo": int((de[ar, col] < 0.01).sum()),
        "unet_rmse64_to_nearest_photo": [round(float(v), 4) for v in du.min(1).values.cpu().numpy()],
        "unet_rmse64_to_copy_photo": [round(float(v), 4) for v in du[ar, col].cpu().numpy()],
        "rank_of_copy_photo_from_unet_face": [int(v) for v in rank],
        "rank_median": med(rank), "rank_q25": q(rank, 0.25), "rank_q75": q(rank, 0.75),
        "rank_top1pct": int((rank <= 0.01 * 2 * NI).sum()),
        "photo_rmse64_to_nearest_other_photo_median": med(dd.min(1).values.cpu().numpy()),
        "unet_rmse64_to_nearest_photo_median": med(du.min(1).values.cpu().numpy()),
        "unet_rmse64_to_random_photo_median": float(du.median()),
        "copy_photo": [int(v) for v in top_i_own[-1]], "copy_mirrored": [bool(v) for v in top_f_own[-1]],
    },
}
np.savez(os.path.join(a.out, "final64.npz"), unet=low(fin["unet"], 64).numpy().astype(np.float16),
         copy=low(fin["copy"], 64).numpy().astype(np.float16), ghost=low(fin["ghost"], 64).numpy().astype(np.float16),
         neff=per["neff"], top_i=top_i, top_i_own=top_i_own, seed0=a.seed0)
rep["elapsed_s"] = time.time() - t0
json.dump(rep, open(os.path.join(a.out, "copier.json"), "w"))
log("final", json.dumps({k: v for k, v in rep["final"].items() if not isinstance(v, list)}))

# ---- sprites ----
ad = os.path.join(a.out, "assets"); os.makedirs(ad, exist_ok=True)
for i in range(SHOW):
    g = np.concatenate([np.concatenate(pics[i]["unet"], 1), np.concatenate(pics[i]["exact"], 1)], 0)
    Image.fromarray(g).save(os.path.join(ad, f"copier_guess_{i:02d}.jpg"), quality=86)
    Image.fromarray(np.concatenate(pics[i]["xt"], 1)).save(os.path.join(ad, f"copier_xt_{i:02d}.jpg"), quality=72)
nnu = du.min(1).indices
rows = [tile(fin["unet"][:SHOW], TG), tile(torch.stack([photo(nnu[i]) for i in range(SHOW)]), TG),
        tile(fin["copy"][:SHOW], TG), tile(torch.stack([photo(col[i]) for i in range(SHOW)]), TG), tile(fin["ghost"][:SHOW], TG)]
Image.fromarray(np.concatenate([np.concatenate(list(r), 1) for r in rows], 0)).save(os.path.join(ad, "copier_finals.jpg"), quality=88)
log("wrote", a.out, "(preflight)" if a.preflight else "")
