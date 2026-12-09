"""Which hypothesis of the eta-family theorem does the real DDPM break?

The theorem (every eta gives the same marginals) assumes the start x_T ~ p_T, the exact score and
continuous time. This run changes one thing at a time on google/ddpm-celebahq-256:
  start "noise": x_T = eps                       (what every sampler does)
  start "pT":    x_T = sqrt(abar_T) x_i + sqrt(1-abar_T) eps, x_i a training photo (an exact draw from p_T)
each with eta = 0 and eta = 1 on the same 100-step grid, sharing eps and the kicks per outcome;
then a 1000-step control (start "noise", eta = 0 and 1) on fewer outcomes.
Reports brightness (mean pixel) mean and sd, per colour channel, against the training set.

Usage: python start_test.py DATA.npy OUT [--preflight] [--n 256] [--n_long 64]
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("out"); p.add_argument("--preflight", action="store_true")
p.add_argument("--n", type=int, default=256); p.add_argument("--n_long", type=int, default=64)
p.add_argument("--batch", type=int, default=128)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
dev = "cpu" if a.preflight else "cuda"
t0 = time.time()
raw = np.load(a.data, mmap_mode="r")
NI = raw.shape[0]
from diffusers import DDPMPipeline
pipe = DDPMPipeline.from_pretrained("google/ddpm-celebahq-256")
dt = torch.float32 if a.preflight else torch.float16
unet = pipe.unet.to(device=dev, dtype=dt).eval()
abar = pipe.scheduler.alphas_cumprod.double().numpy()
N = 4 if a.preflight else a.n
rng = np.random.default_rng(7)
photo = rng.choice(NI, size=N, replace=False)
flipm = rng.random(N) < 0.5

def eps_of(i):
    return torch.randn(3, 256, 256, generator=torch.Generator("cpu").manual_seed(5000 + i))

def photo_of(i):
    x = torch.from_numpy(np.array(raw[photo[i]])).permute(2, 0, 1).float() / 127.5 - 1
    return x.flip(-1) if flipm[i] else x

def sample(idx, start, eta, S):
    ts = [999 - (1000 // S) * k for k in range(S)]
    al = [float(abar[t]) for t in ts] + [1.0]
    B = len(idx)
    e0 = torch.stack([eps_of(i) for i in idx])
    if start == "pT":
        x0 = torch.stack([photo_of(i) for i in idx])
        x = math.sqrt(al[0]) * x0 + math.sqrt(1 - al[0]) * e0
    else:
        x = e0
    x = x.to(dev)
    gens = [torch.Generator("cpu").manual_seed(900000 + i) for i in idx]
    for k, t in enumerate(ts):
        if a.preflight and k >= 1:
            break
        e = unet(x.to(dt), torch.full((B,), t, device=dev, dtype=torch.long)).sample.float() if not a.preflight else 0.7 * x
        x0h = (x - math.sqrt(1 - al[k]) * e) / math.sqrt(al[k])
        at, as_ = al[k], al[k + 1]
        sig = eta * math.sqrt((1 - as_) / (1 - at)) * math.sqrt(max(0.0, 1 - at / as_)) if as_ < 1 else 0.0
        z = torch.stack([torch.randn(3, 256, 256, generator=g) for g in gens]).to(dev) if eta > 0 else 0.0   # drawn every step so kicks align
        x = math.sqrt(as_) * x0h + math.sqrt(max(0.0, 1 - as_ - sig ** 2)) * e + sig * z
    return F.interpolate(x.clamp(-1, 1), size=(64, 64), mode="area").cpu()

def stats(f):                       # f: (n,3,64,64) in [-1,1]
    b = f.reshape(f.shape[0], -1).mean(1); c = f.mean((2, 3))
    return {"n": int(f.shape[0]), "brightness_mean": float(b.mean()), "brightness_sd": float(b.std(unbiased=True)),
            "channel_mean": [float(v) for v in c.mean(0)], "channel_sd": [float(v) for v in c.std(0, unbiased=True)],
            "contrast_mean": float(f.reshape(f.shape[0], -1).std(1).mean())}

rep = {"config": vars(a), "abar_T": float(abar[999]), "runs": {}}
# the training set itself, in the same 64x64 space (a fixed random subset of 4000 photos, mirrored at random)
sub = np.sort(rng.choice(NI, size=64 if a.preflight else 4000, replace=False))
d = torch.cat([F.interpolate(torch.from_numpy(np.array(raw[sub[k:k + 500]])).permute(0, 3, 1, 2).float() / 127.5 - 1, size=(64, 64), mode="area") for k in range(0, len(sub), 500)])
rep["data"] = stats(d)
print("data", rep["data"], flush=True)
out = {"data64": d.numpy().astype(np.float16)}
jobs = [(st, eta, 100, N) for st in ("noise", "pT") for eta in (0.0, 1.0)] + [("noise", eta, 1000, min(N, a.n_long)) for eta in (1.0, 0.0)]
for st, eta, S, n in jobs:
    fs = [sample(list(range(k, min(k + a.batch, n))), st, eta, S) for k in range(0, n, a.batch)]
    f = torch.cat(fs); key = f"{st}_eta{int(eta)}_S{S}"
    rep["runs"][key] = stats(f); out[key] = f.numpy().astype(np.float16)
    print(key, rep["runs"][key], "sec", round(time.time() - t0), flush=True)
    rep["elapsed_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    if not a.preflight:
        np.savez(os.path.join(a.out, "final64.npz"), photo=photo, flip=flipm, **out)
print("preflight ok (one fake step per job, no U-Net forward)" if a.preflight else "done", flush=True)
