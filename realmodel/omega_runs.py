#!/usr/bin/env python
"""Real-model runs for the Omega-axis demo page (google/ddpm-celebahq-256).

An outcome omega = (x_T, z_1, ..., z_S): the start noise and every per-step kick.
Each outcome owns seeded generators, so a run is fixed by (omega, eta schedule),
and runs that share omega share x_T and every kick exactly.

Sampler: the DDIM eta-family on S "trailing" steps of the 1000-step DDPM grid,
  x0 = (x_t - sqrt(1-a_t) e) / sqrt(a_t)
  sig = eta * sqrt((1-a_s)/(1-a_t)) * sqrt(1 - a_t/a_s)
  x_s = sqrt(a_s) x0 + sqrt(1 - a_s - sig^2) e + sig z,
with no clipping inside the update (eta=0: DDIM/ODE, eta=1: DDPM posterior variance).

Experiments, one autonomous pipeline (report.json is written last):
  sheet  : a 1D slice of Omega: x_T on a quarter circle cos(th) a + sin(th) b (each
           point exactly N(0,I)), independent kicks per point; x eta x time.
  law    : N iid outcomes, eta=0 and eta=1 on the same omega.
  memory : eta sweep and one-window eta schedules on the first M law outcomes.
  bar    : forward-noise generated faces, recover the reverse-time kicks, rerun.
"""
import argparse, json, math, os, sys, time, platform
import numpy as np
import torch
import torch.nn.functional as F

MODEL = "google/ddpm-celebahq-256"
SHAPE = (3, 256, 256)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--sheet-n", type=int, default=40)
    p.add_argument("--sheet-etas", default="0,0.1,0.25,0.5,1")
    p.add_argument("--law-n", type=int, default=512)
    p.add_argument("--mem-n", type=int, default=128)
    p.add_argument("--mem-etas", default="0.05,0.1,0.2,0.35,0.5,0.75")
    p.add_argument("--windows", type=int, default=5)
    p.add_argument("--bar-n", type=int, default=8)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--tile", type=int, default=128)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--only", default="sheet,law,memory,bar")
    p.add_argument("--preflight", action="store_true",
                   help="CPU, real model load, fake eps-model, tiny sizes: no real forward pass")
    a = p.parse_args()
    if a.preflight:
        a.steps, a.sheet_n, a.sheet_etas, a.law_n, a.mem_n = 4, 3, "0,1", 4, 2
        a.mem_etas, a.windows, a.bar_n, a.batch, a.tile = "0.5", 2, 2, 3, 32
    return a


def gen(seed, device):
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


class Eps:
    """epsilon-prediction model; in preflight a cheap stand-in after a real load."""

    def __init__(self, args, device):
        from diffusers import DDPMPipeline
        pipe = DDPMPipeline.from_pretrained(MODEL)
        self.sched = pipe.scheduler
        self.fake = args.preflight
        self.dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
        if self.fake:
            self.dt = torch.float32
        self.unet = pipe.unet.to(device=device, dtype=self.dt).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, x, t):
        if self.fake:
            return 0.7 * x
        tt = torch.full((x.shape[0],), int(t), device=x.device, dtype=torch.long)
        return self.unet(x.to(self.dt), tt).sample.float()


def make_grid(S, sched):
    betas = np.linspace(1e-4, 0.02, 1000, dtype=np.float64)
    abar = np.cumprod(1.0 - betas)
    ref = sched.alphas_cumprod.double().numpy()
    assert np.allclose(abar, ref, rtol=1e-4, atol=1e-7), "alpha-bar differs from the scheduler"
    ts = [999 - k * (1000 // S) for k in range(S)]
    a = [float(abar[t]) for t in ts] + [1.0]
    return ts, a


def to_u8(x, tile):
    """[-1,1] images (B,3,H,W) -> uint8 (B,tile,tile,3)."""
    y = F.interpolate(x.float(), size=(tile, tile), mode="area") if x.shape[-1] != tile else x.float()
    return ((y.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def low(x, s):
    return F.adaptive_avg_pool2d(x.float(), s).to(torch.float16).cpu().numpy()


def run_jobs(jobs, eps, grid, args, device, ckpts=(), per_step=False, full=False, label=""):
    """Each job: xT (3,256,256) tensor, zseed, etas (S,). Returns dict of arrays."""
    ts, a = grid
    S = len(ts)
    res = {"final64": [], "final_u8": []}
    if ckpts:
        res["ck_xt"], res["ck_x0"] = [], []
    if per_step:
        res["low_x0"], res["low_xt"] = [], []
    if full:
        res["final_full"] = []
    nb = math.ceil(len(jobs) / args.batch)
    t_start = time.time()
    for bi, c0 in enumerate(range(0, len(jobs), args.batch)):
        J = jobs[c0:c0 + args.batch]
        B = len(J)
        x = torch.stack([j["xT"] for j in J]).to(device).float()
        gens = [gen(j["zseed"], device) for j in J]
        etas = torch.tensor(np.stack([j["etas"] for j in J]), device=device, dtype=torch.float32)
        ck_xt, ck_x0, lx0, lxt = {}, {}, [], []
        for k in range(S):
            at, as_ = a[k], a[k + 1]
            e = eps(x, ts[k])
            x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
            if k in ckpts:
                ck_xt[k], ck_x0[k] = to_u8(x, args.tile), to_u8(x0, args.tile)
            if per_step:
                lx0.append(low(x0.clamp(-1, 1), 32))
                lxt.append(low(x, 32))
            sig = etas[:, k] * math.sqrt((1 - as_) / (1 - at)) * math.sqrt(max(0.0, 1 - at / as_))
            z = torch.stack([torch.randn(SHAPE, generator=g, device=device) for g in gens])
            d = torch.sqrt(torch.clamp(1 - as_ - sig ** 2, min=0.0)).view(-1, 1, 1, 1)
            x = math.sqrt(as_) * x0 + d * e + sig.view(-1, 1, 1, 1) * z
            if not torch.isfinite(x).all():
                raise RuntimeError(f"non-finite state in {label} batch {bi} step {k}")
        if S in ckpts:
            ck_xt[S] = ck_x0[S] = to_u8(x, args.tile)
        if per_step:
            lx0.append(low(x.clamp(-1, 1), 32))
            lxt.append(low(x, 32))
        res["final64"].append(low(x.clamp(-1, 1), 64))
        res["final_u8"].append(to_u8(x, args.tile))
        if full:
            res["final_full"].append(x.cpu())
        if ckpts:
            res["ck_xt"].append(np.stack([ck_xt[k] for k in sorted(ckpts)], 1))
            res["ck_x0"].append(np.stack([ck_x0[k] for k in sorted(ckpts)], 1))
        if per_step:
            res["low_x0"].append(np.stack(lx0, 1))
            res["low_xt"].append(np.stack(lxt, 1))
        el = time.time() - t_start
        log(f"{label}: batch {bi + 1}/{nb} done, {(c0 + B) * S / el:.1f} image-steps/s")
    out = {}
    for k, v in res.items():
        out[k] = torch.cat(v) if k == "final_full" else np.concatenate(v)
    return out


def w1(p, q):
    return float(np.mean(np.abs(np.sort(p) - np.sort(q))))


def law_xT(i, device):
    return torch.randn(SHAPE, generator=gen(10_000 + i, device), device=device)


def main():
    args = parse()
    device = "cpu" if args.preflight else "cuda"
    if not args.preflight and not torch.cuda.is_available():
        sys.exit("CUDA not available")
    os.makedirs(args.out, exist_ok=True)
    only = set(args.only.split(","))
    torch.backends.cudnn.benchmark = True
    eps = Eps(args, device)
    grid = make_grid(args.steps, eps.sched)
    ts, a = grid
    S = args.steps
    import diffusers
    cfg = dict(vars(args), model=MODEL, ts=ts, abar=a, torch=torch.__version__,
               diffusers=diffusers.__version__, host=platform.node(),
               gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
               started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    json.dump(cfg, open(f"{args.out}/config.json", "w"), indent=1)
    rep = {"config": cfg}
    zeros, ones = np.zeros(S), np.ones(S)

    # ---------------- sheet: a 1D slice of Omega ----------------
    if "sheet" in only:
        etas = [float(e) for e in args.sheet_etas.split(",")]
        n = args.sheet_n
        A = torch.randn(SHAPE, generator=gen(1, device), device=device)
        Bv = torch.randn(SHAPE, generator=gen(2, device), device=device)
        th = np.linspace(0, math.pi / 2, n)
        ckpts = sorted({min(S, round(S * f)) for f in (0, .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95, 1)})
        jobs = [dict(xT=math.cos(t) * A + math.sin(t) * Bv, zseed=30_000 + i, etas=np.full(S, e))
                for e in etas for i, t in enumerate(th)]
        r = run_jobs(jobs, eps, grid, args, device, ckpts=set(ckpts), per_step=True, label="sheet")
        sh = lambda v: v.reshape((len(etas), n) + v.shape[1:])
        np.savez(f"{args.out}/sheet.npz", etas=np.array(etas), theta=th, ckpts=np.array(ckpts),
                 ck_xt=sh(r["ck_xt"]), ck_x0=sh(r["ck_x0"]), low_x0=sh(r["low_x0"]),
                 low_xt=sh(r["low_xt"]), final_u8=sh(r["final_u8"]))
        rep["sheet"] = dict(etas=etas, n=n, ckpts=ckpts)
        log("sheet saved")

    # ---------------- law: same omega, eta 0 vs eta 1 ----------------
    if "law" in only or "memory" in only:
        n = args.law_n
        jobs = [dict(xT=law_xT(i, device), zseed=20_000 + i, etas=e) for e in (zeros, ones) for i in range(n)]
        r = run_jobs(jobs, eps, grid, args, device, label="law")
        f64 = r["final64"].reshape(2, n, -1).astype(np.float32)
        np.savez(f"{args.out}/law.npz", final64=r["final64"].reshape((2, n) + r["final64"].shape[1:]),
                 final_u8=r["final_u8"].reshape((2, n) + r["final_u8"].shape[1:]))
        f0, f1 = f64
        nrm = lambda d: np.sqrt((d ** 2).sum(-1))
        sh1 = np.roll(np.arange(n), 1)
        L = dict(n=n,
                 rmse_same_omega=float(nrm(f0 - f1).mean() / math.sqrt(f0.shape[1])),
                 rmse_other_omega=float(nrm(f0 - f1[sh1]).mean() / math.sqrt(f0.shape[1])),
                 rmse_ode_ode_other=float(nrm(f0 - f0[sh1]).mean() / math.sqrt(f0.shape[1])),
                 rmse_sde_sde_other=float(nrm(f1 - f1[sh1]).mean() / math.sqrt(f0.shape[1])))
        X = np.concatenate([f0, f1])
        mu = X.mean(0)
        _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
        V = Vt[:4].T
        P0, P1 = (f0 - mu) @ V, (f1 - mu) @ V
        h = n // 2
        L["pc"] = [dict(k=k + 1, var_frac=float(sv[k] ** 2 / (sv ** 2).sum()), sd=float(np.concatenate([P0[:, k], P1[:, k]]).std()),
                        w1_ode_vs_sde=w1(P0[:h, k], P1[h:, k]), w1_ode_vs_ode=w1(P0[:h, k], P0[h:, k]),
                        w1_sde_vs_sde=w1(P1[:h, k], P1[h:, k]),
                        corr_same_omega=float(np.corrcoef(P0[:, k], P1[:, k])[0, 1]))
                   for k in range(4)]
        L["brightness"] = dict(ode_mean=float(f0.mean()), sde_mean=float(f1.mean()),
                               ode_sd=float(f0.mean(1).std()), sde_sd=float(f1.mean(1).std()))
        np.savez(f"{args.out}/law_pca.npz", mu=mu, V=V, P0=P0, P1=P1)
        rep["law"] = L
        log("law:", json.dumps({k: v for k, v in L.items() if k != "pc"}))
        law_f0, law_f1 = f0, f1

    # ---------------- memory: eta sweep and eta windows ----------------
    if "memory" in only:
        m = args.mem_n
        metas = [float(e) for e in args.mem_etas.split(",")]
        W = args.windows
        wins = [(round(S * w / W), round(S * (w + 1) / W)) for w in range(W)]
        sched = [np.full(S, e) for e in metas]
        for lo, hi in wins:
            s = np.zeros(S)
            s[lo:hi] = 1.0
            sched.append(s)
        jobs = [dict(xT=law_xT(i, device), zseed=20_000 + i, etas=s) for s in sched for i in range(m)]
        r = run_jobs(jobs, eps, grid, args, device, label="memory")
        fm = r["final64"].reshape(len(sched), m, -1).astype(np.float32)
        np.savez(f"{args.out}/memory.npz", final64=r["final64"].reshape((len(sched), m) + r["final64"].shape[1:]),
                 final_u8=r["final_u8"].reshape((len(sched), m) + r["final_u8"].shape[1:]))
        ref = law_f0[:m]
        sh1 = np.roll(np.arange(m), 1)

        def mem(f):
            return float(1 - ((f - ref) ** 2).sum(-1).mean() / ((f - ref[sh1]) ** 2).sum(-1).mean())

        curve = [dict(eta=0.0, memory=mem(law_f0[:m]))] + \
                [dict(eta=e, memory=mem(fm[j])) for j, e in enumerate(metas)] + \
                [dict(eta=1.0, memory=mem(law_f1[:m]))]
        curve.sort(key=lambda d: d["eta"])
        wcurve = [dict(steps=[lo, hi], t_from=ts[lo], t_to=ts[hi - 1], memory=mem(fm[len(metas) + j]))
                  for j, (lo, hi) in enumerate(wins)]
        rep["memory"] = dict(n=m, eta_curve=curve, windows=wcurve)
        log("memory:", json.dumps(rep["memory"]))

    # ---------------- bar: reverse-time noise from a forward path ----------------
    if "bar" in only:
        nb = args.bar_n
        r = run_jobs([dict(xT=law_xT(i, device), zseed=20_000 + i, etas=zeros) for i in range(nb)],
                     eps, grid, args, device, full=True, label="bar-x0")
        X0 = r["final_full"].to(device)
        path = [None] * (S + 1)
        path[S] = X0
        g = [gen(50_000 + i, device) for i in range(nb)]
        for k in range(S - 1, -1, -1):
            xi = torch.stack([torch.randn(SHAPE, generator=gi, device=device) for gi in g])
            path[k] = math.sqrt(a[k] / a[k + 1]) * path[k + 1] + math.sqrt(1 - a[k] / a[k + 1]) * xi

        def coef(k, eta):
            at, as_ = a[k], a[k + 1]
            sig = eta * math.sqrt((1 - as_) / (1 - at)) * math.sqrt(max(0.0, 1 - at / as_))
            return at, as_, sig, math.sqrt(max(0.0, 1 - as_ - sig ** 2))

        kick_var, kick_mean, kick_lag, kicks = [], [], [], []
        for k in range(S - 1):
            at, as_, sig, d = coef(k, 1.0)
            e = eps(path[k], ts[k])
            x0 = (path[k] - math.sqrt(1 - at) * e) / math.sqrt(at)
            z = (path[k + 1] - (math.sqrt(as_) * x0 + d * e)) / sig
            kicks.append(z)
            kick_mean.append(float(z.mean()))
            kick_var.append(float(z.var()))
            if k:
                p = kicks[-2]
                kick_lag.append(float(((z - z.mean()) * (p - p.mean())).mean() / (z.std() * p.std())))

        def reverse(x, eta, kick):
            for k in range(S):
                at, as_, sig, d = coef(k, eta)
                e = eps(x, ts[k])
                x0 = (x - math.sqrt(1 - at) * e) / math.sqrt(at)
                x = math.sqrt(as_) * x0 + d * e + (sig * kick(k) if sig > 0 else 0)
            return x

        same = reverse(path[0].clone(), 1.0, lambda k: kicks[k])
        gf = [gen(40_000 + i, device) for i in range(nb)]
        fresh = reverse(path[0].clone(), 1.0, lambda k: torch.stack([torch.randn(SHAPE, generator=gi, device=device) for gi in gf]))
        ode = reverse(path[0].clone(), 0.0, None)
        x = X0.clone()
        for k in range(S - 1, -1, -1):
            e = eps(x, ts[k + 1] if k + 1 < S else 0)
            x0 = (x - math.sqrt(1 - a[k + 1]) * e) / math.sqrt(a[k + 1])
            x = math.sqrt(a[k]) * x0 + math.sqrt(1 - a[k]) * e
        xinv = x
        round_trip = reverse(xinv.clone(), 0.0, None)
        rm = lambda u, v: [float(((u[i] - v[i]) ** 2).mean().sqrt()) for i in range(nb)]
        other = X0[torch.roll(torch.arange(nb), 1)]
        rep["bar"] = dict(
            n=nb, rmse_vs_x0=dict(sde_same_kicks=rm(same, X0), sde_fresh_kicks=rm(fresh, X0),
                                  ode_from_forward_noise=rm(ode, X0), ode_inversion_round_trip=rm(round_trip, X0),
                                  unrelated_face=rm(other, X0)),
            kicks=dict(var=kick_var, mean=kick_mean, lag1_corr=kick_lag, t=ts[:S - 1]),
            xT_std=dict(forward=float(path[0].std()), inversion=float(xinv.std())))
        tile = lambda v: to_u8(v.clamp(-1, 1), args.tile)
        np.savez(f"{args.out}/bar.npz", x0=tile(X0), forward_xT=tile(path[0]), sde_same=tile(same),
                 sde_fresh=tile(fresh), ode_fwd=tile(ode), inversion_xT=tile(xinv), round_trip=tile(round_trip))
        log("bar:", json.dumps({k: (v if k != "kicks" else "...") for k, v in rep["bar"].items()}))

    rep["elapsed_s"] = time.time() - T0
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    json.dump(rep, open(f"{args.out}/report.json", "w"), indent=1)
    log("report written:", f"{args.out}/report.json")


if __name__ == "__main__":
    main()
