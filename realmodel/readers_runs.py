"""The same outcome omega (one start noise eps), read by other models.

  church   google/ddpm-church-256: the same DDPM architecture and schedule, trained on churches.
           Sampled like the face model: DDIM eta=0 from x_T = eps.
  ve       google/ncsnpp-celebahq-256: the VE score model of Song et al. (2021), trained on the
           same faces by another group, with another architecture and another SDE family.
  ve_ffhq  google/ncsnpp-ffhq-256: the same VE model trained on other photos (FFHQ).

VE models work on [0,1] images with x_sigma = x0 + sigma * eps. The VP state at T is
x_T = alpha_T x0 + sigma_T eps, so (x_T/alpha_T + 1)/2 = x0_[0,1] + (sigma_T / 2 alpha_T) eps: the VP
start corresponds to VE noise level sigma_0 = sigma_T / (2 alpha_T) (78.7 here) with the same eps.
The VE probability flow ODE dx/dsigma = -sigma * score is integrated from sigma_0 with the
exponential-Euler (DDIM) step x' = D + (sigma'/sigma)(x - D), D = x + sigma^2 score, or Heun.

Usage: python readers_runs.py OUT [--preflight] [--n 128] [--which church,ve,ve_ffhq]
       [--ve_start match|max] [--ve_steps 200] [--ve_solver euler|heun] [--ve_norm]
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("--preflight", action="store_true")
p.add_argument("--n", type=int, default=128); p.add_argument("--show", type=int, default=24)
p.add_argument("--batch", type=int, default=32); p.add_argument("--seed0", type=int, default=1000)
p.add_argument("--which", default="church,ve,ve_ffhq")
p.add_argument("--ve_start", default="match", choices=["match", "max"])
p.add_argument("--ve_steps", type=int, default=200); p.add_argument("--ve_solver", default="euler", choices=["euler", "heun"])
p.add_argument("--ve_norm", default="none", choices=["none", "one", "rho"],
               help="rescale the noise estimate at every step: to unit RMS (one), or, while sigma > --ve_norm_until, to the RMS "
                    "that the start noise of this outcome implies (rho)")
p.add_argument("--ve_norm_until", type=float, default=2.0); p.add_argument("--ve_v", type=float, default=0.069,
               help="mean variance of a training pixel on [0, 1] images (trace of the covariance / dimension)")
p.add_argument("--ve_smin", type=float, default=0.01)
p.add_argument("--tag", default="")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
dev = "cpu" if a.preflight else "cuda"
t0 = time.time()
log = lambda *s: print(*s, "| sec", round(time.time() - t0), flush=True)
N = 2 if a.preflight else a.n
SHOW = min(a.show, N)
VE_ID = {"ve": "google/ncsnpp-celebahq-256", "ve_ffhq": "google/ncsnpp-ffhq-256"}
VP_ID = {"church": "google/ddpm-church-256", "faces": "google/ddpm-celebahq-256"}


def eps_of(i):
    return torch.randn(3, 256, 256, generator=torch.Generator("cpu").manual_seed(a.seed0 + i))


def tile(x, s):
    y = F.interpolate(x.float().clamp(-1, 1), size=(s, s), mode="area")
    return ((y + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def hf(x):                                                           # high-frequency RMS: image minus its 4x4 block average
    y = x.float().clamp(-1, 1)
    return float((y - F.interpolate(F.avg_pool2d(y, 4), scale_factor=4, mode="nearest")).pow(2).mean().sqrt())


def vp(model_id):
    from diffusers import DDPMPipeline
    pipe = DDPMPipeline.from_pretrained(model_id)
    unet = pipe.unet.to(dev).eval()
    abar = pipe.scheduler.alphas_cumprod.double()
    ref = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    assert torch.allclose(abar, ref, rtol=1e-4, atol=1e-7), "schedule differs from the face model's"
    ts = [999 - 10 * k for k in range(100)]
    al = [float(abar[t]) for t in ts] + [1.0]
    out = []
    for b0 in range(0, N, a.batch):
        ids = range(b0, min(b0 + a.batch, N))
        x = torch.stack([eps_of(i) for i in ids]).to(dev).double()
        for k, t in enumerate(ts[:2] if a.preflight else ts):
            e = 0.7 * x if a.preflight else unet(x.float(), torch.full((len(ids),), t, device=dev, dtype=torch.long)).sample.double()
            x0 = (x - math.sqrt(1 - al[k]) * e) / math.sqrt(al[k])
            x = math.sqrt(al[k + 1]) * x0 + math.sqrt(1 - al[k + 1]) * e
        out.append(x.float().cpu()); log(model_id, "batch", b0)
    del unet
    return torch.cat(out), {"model": model_id, "sampler": "DDIM eta=0, 100 steps"}


def ve(model_id):
    from diffusers import ScoreSdeVePipeline
    from huggingface_hub import hf_hub_download
    pipe = ScoreSdeVePipeline.from_pretrained(model_id)
    unet = pipe.unet
    # the checkpoint stores the Fourier time-embedding weight as time_proj.W; diffusers expects time_proj.weight
    sd = torch.load(hf_hub_download(model_id, "diffusion_pytorch_model.bin"), map_location="cpu", weights_only=True)
    assert unet.time_proj.weight.shape == sd["time_proj.W"].shape
    unet.time_proj.weight.copy_(sd["time_proj.W"]); del sd
    unet = unet.to(dev).eval()
    smax = float(pipe.scheduler.config.sigma_max)
    abT = float(torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)[999])
    s0 = math.sqrt(1 - abT) / (2 * math.sqrt(abT)) if a.ve_start == "match" else smax
    sig = np.exp(np.linspace(math.log(s0), math.log(a.ve_smin), a.ve_steps + 1))
    model = lambda x, s: 0.0 * x if a.preflight else unet(x.float(), torch.full((x.shape[0],), s, device=dev)).sample.double()
    out, diag = [], []
    for b0 in range(0, N, a.batch):
        ids = range(b0, min(b0 + a.batch, N))
        x = (0.5 + s0 * torch.stack([eps_of(i) for i in ids])).to(dev).double()
        rho = ((x - 0.5) / s0).reshape(x.shape[0], -1).pow(2).mean(1).sqrt()      # RMS of this outcome's start noise, 1 +- 0.0016
        rms = lambda e: e.reshape(e.shape[0], -1).pow(2).mean(1).sqrt()

        def fix(e, s):
            if a.ve_norm == "one":
                return e / rms(e).reshape(-1, 1, 1, 1)
            if a.ve_norm == "rho" and s > a.ve_norm_until:
                # for a prior of variance v per coordinate, |x - E[x0|x]| / s = rho * s / sqrt(s^2 + v) when s^2 >> v
                return e * (rho * s / math.sqrt(s * s + a.ve_v) / rms(e)).reshape(-1, 1, 1, 1)
            return e

        D = x
        for k in range(2 if a.preflight else a.ve_steps):
            s, sn = float(sig[k]), float(sig[k + 1])
            D = x + s * s * model(x, s)
            e = (x - D) / s                                          # the noise estimate
            r = e.reshape(e.shape[0], -1).pow(2).mean(1).sqrt()
            if b0 == 0 and k % 20 == 0:
                diag.append([round(s, 4), round(float(r.mean()), 4), round(float(r.min()), 4), round(float(r.max()), 4)])
            if b0 == 0 and k == 0:
                rep_rho = [[round(float(v), 5) for v in rho], [round(float(v), 5) for v in r]]
            e = fix(e, s)
            if a.ve_solver == "heun" and k < a.ve_steps - 1:
                xp = x + (sn - s) * e
                e2 = (xp - (xp + sn * sn * model(xp, sn))) / sn
                e2 = fix(e2, sn)
                x = x + (sn - s) * 0.5 * (e + e2)
            else:
                x = x + (sn - s) * e
        out.append((2 * D - 1).float().cpu()); log(model_id, "batch", b0)
    del unet
    return torch.cat(out), {"model": model_id, "sampler": f"VE probability flow ODE, {a.ve_solver}, {a.ve_steps} steps", "sigma_start": s0,
                            "sigma_end": a.ve_smin, "norm_correction": a.ve_norm, "norm_until": a.ve_norm_until,
                            "start_noise_rms_vs_first_estimate_rms": rep_rho, "noise_rms_by_sigma": diag}


rep = {"n": N, "seed0": a.seed0, "readers": {}}
arrs = {}
for w in a.which.split(","):
    x, info = (ve(VE_ID[w]) if w in VE_ID else vp(VP_ID[w]))
    info["high_freq_rms"] = hf(x)
    rep["readers"][w] = info
    arrs[w] = F.interpolate(x.clamp(-1, 1), size=(64, 64), mode="area").numpy().astype(np.float16)
    Image.fromarray(np.concatenate(list(tile(x[:SHOW], 128)), 1)).save(os.path.join(a.out, f"reader_{w}{a.tag}.jpg"), quality=88)
    log(w, json.dumps(info)[:700])
    if dev == "cuda":
        torch.cuda.empty_cache()
np.savez(os.path.join(a.out, f"readers64{a.tag}.npz"), **arrs)
rep["elapsed_s"] = time.time() - t0
json.dump(rep, open(os.path.join(a.out, f"readers{a.tag}.json"), "w"), indent=1)
log("wrote", a.out, "(preflight)" if a.preflight else "")
