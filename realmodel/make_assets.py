#!/usr/bin/env python
"""Turn omega_runs.py outputs into web assets: JPEG sprites and one JSON file.

usage: python make_assets.py RUN_DIR OUT_DIR [--tile 96]
"""
import argparse, json, os
import numpy as np
from PIL import Image


def sprite(tiles, cols, path, size, q=80):
    """tiles: (N,h,w,3) uint8 -> grid image, row-major with `cols` columns."""
    n = len(tiles)
    rows = -(-n // cols)
    im = Image.new("RGB", (cols * size, rows * size))
    for i, t in enumerate(tiles):
        im.paste(Image.fromarray(t).resize((size, size), Image.LANCZOS), ((i % cols) * size, (i // cols) * size))
    im.save(path, quality=q, optimize=True, progressive=True)
    return os.path.getsize(path)


def r3(a):
    return np.round(np.asarray(a, dtype=np.float64), 3).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--tile", type=int, default=96)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = json.load(open(f"{a.run}/report.json"))
    data = {"config": {k: rep["config"][k] for k in ("model", "steps", "ts", "abar", "torch", "diffusers", "gpu", "started")},
            "elapsed_s": rep["elapsed_s"], "sizes": {}}
    T = a.tile

    # sheet: per eta, sprites of x_t and x0-hat (rows = checkpoints, cols = outcomes)
    if os.path.exists(f"{a.run}/sheet.npz"):
        z = np.load(f"{a.run}/sheet.npz")
        etas, ck = z["etas"], z["ckpts"]
        E, n = z["ck_x0"].shape[:2]
        lx0 = z["low_x0"].astype(np.float32).reshape(E, n, z["low_x0"].shape[2], -1)  # E,n,S+1,D
        A, B = lx0[0, 0, -1], lx0[0, -1, -1]   # final eta=0 faces at the two ends of the slice
        d = B - A
        c_ab = ((lx0 - A) @ d) / (d @ d)                      # 0 at face A, 1 at face B
        fin = lx0[:, :, -1]                                   # E,n,D
        mu = fin.reshape(-1, fin.shape[-1]).mean(0)
        _, _, Vt = np.linalg.svd(fin.reshape(-1, fin.shape[-1]) - mu, full_matrices=False)
        pc1 = (lx0 - mu) @ Vt[0]
        sd = float(((fin.reshape(-1, fin.shape[-1]) - mu) @ Vt[0]).std())
        for e in range(E):
            for kind in ("x0", "xt"):
                tiles = z[f"ck_{kind}"][e].transpose(1, 0, 2, 3, 4).reshape(-1, *z[f"ck_{kind}"].shape[-3:])
                fn = f"sheet_{kind}_eta{e}.jpg"
                data["sizes"][fn] = sprite(tiles, n, f"{a.out}/{fn}", T, q=55 if kind == "xt" else 80)  # noise compresses badly
        data["sheet"] = {"etas": r3(etas), "n": int(n), "ckpts": ck.tolist(), "tile": T,
                         "theta": r3(z["theta"]), "c_ab": r3(c_ab), "pc1": r3(pc1 / sd)}

    # law: PCA coordinates and face thumbnails for a scatter
    if os.path.exists(f"{a.run}/law_pca.npz"):
        P = np.load(f"{a.run}/law_pca.npz")
        L = np.load(f"{a.run}/law.npz")["final_u8"]           # 2,n,h,w,3
        n = L.shape[1]
        m = min(n, 256)
        for e in (0, 1):
            fn = f"law_eta{e}.jpg"
            data["sizes"][fn] = sprite(L[e, :m], 16, f"{a.out}/{fn}", 64)
        data["law"] = dict(rep["law"], shown=m, P0=r3(P["P0"][:, :2]), P1=r3(P["P1"][:, :2]))

    if "memory" in rep:
        mem = json.loads(json.dumps(rep["memory"]))
        k_eta = len(mem["eta_curve"]) - 2
        # Recompute memory with an all-pairs denominator, the definition the toy uses:
        # 1 - E|f(w) - f0(w)|^2 / E|f(w) - f0(w')|^2, with E|f - f0'|^2 = E|f|^2 - 2 E[f].E[f0] + E|f0|^2.
        fm = np.load(f"{a.run}/memory.npz")["final64"].astype(np.float64)
        m = fm.shape[1]
        fm = fm.reshape(fm.shape[0], m, -1)
        fl = np.load(f"{a.run}/law.npz")["final64"].astype(np.float64)
        fl = fl.reshape(2, fl.shape[1], -1)[:, :m]
        ref = fl[0]

        def memo(f):
            same = ((f - ref) ** 2).sum(-1).mean()
            other = (f ** 2).sum(-1).mean() - 2 * f.mean(0) @ ref.mean(0) + (ref ** 2).sum(-1).mean()
            return float(1 - same / other)

        etas_sorted = [p["eta"] for p in mem["eta_curve"]]           # 0, mem etas..., 1 (sorted)
        finals = [fl[0]] + [fm[j] for j in range(k_eta)] + [fl[1]]
        mem["eta_curve"] = [dict(eta=e, memory=memo(f), memory_shift1=p["memory"])
                            for e, f, p in zip(etas_sorted, finals, mem["eta_curve"])]
        for j, w in enumerate(mem["windows"]):
            w["memory_shift1"] = w["memory"]
            w["memory"] = memo(fm[k_eta + j])
        lam = lambda ab: 0.5 * np.log(ab / (1 - ab)) if ab < 1 else float("inf")
        ab = rep["config"]["abar"]
        for w in mem["windows"]:
            lo, hi = w["steps"]
            w["lam"] = [round(float(lam(ab[lo])), 2), round(float(lam(ab[hi])), 2) if hi < len(ab) - 1 else None]
        data["memory"] = mem
        z = np.load(f"{a.run}/memory.npz")["final_u8"]          # K,m,h,w,3 (mem etas then windows)
        L = np.load(f"{a.run}/law.npz")["final_u8"]
        rows = min(6, z.shape[1])
        cols = [L[0, :rows]] + [z[j, :rows] for j in range(k_eta)] + [L[1, :rows]]   # eta increasing
        tiles = np.stack(cols, 1).reshape(-1, *L.shape[-3:])
        data["sizes"]["memory.jpg"] = sprite(tiles, len(cols), f"{a.out}/memory.jpg", T)
        wt = np.stack([L[0, :rows]] + [z[k_eta + j, :rows] for j in range(len(rep["memory"]["windows"]))], 1)
        data["sizes"]["windows.jpg"] = sprite(wt.reshape(-1, *L.shape[-3:]), wt.shape[1], f"{a.out}/windows.jpg", T)

    if "bar" in rep:
        z = np.load(f"{a.run}/bar.npz")
        keys = ["x0", "forward_xT", "sde_same", "sde_fresh", "ode_fwd", "inversion_xT", "round_trip"]
        tiles = np.stack([z[k] for k in keys], 1).reshape(-1, *z["x0"].shape[1:])
        data["sizes"]["bar.jpg"] = sprite(tiles, len(keys), f"{a.out}/bar.jpg", 128)
        b = rep["bar"]
        data["bar"] = dict(n=b["n"], keys=keys, rmse_vs_x0={k: r3(v) for k, v in b["rmse_vs_x0"].items()},
                           kick_var=r3(b["kicks"]["var"]), kick_t=b["kicks"]["t"],
                           kick_lag1=r3(b["kicks"]["lag1_corr"]), kick_mean=r3(b["kicks"]["mean"]), xT_std=b["xT_std"])

    json.dump(data, open(f"{a.out}/real.json", "w"), separators=(",", ":"))
    data["sizes"]["real.json"] = os.path.getsize(f"{a.out}/real.json")
    print(json.dumps(data["sizes"], indent=1), "total MB", round(sum(data["sizes"].values()) / 2 ** 20, 2))


if __name__ == "__main__":
    main()
