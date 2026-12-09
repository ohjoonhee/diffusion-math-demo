"""Agreement between the readers of one outcome omega -> site/assets/readers.json.

Readers: the exact minimizer's output ("copy"), the trained DDPM ("unet"), the Gaussian flow
("ghost") from copier_runs.py; other models from readers_runs.py. Every reader saw the same
start noise eps_i for outcome i.

For readers A and B (64x64 outputs, each reader's mean image removed):
  same   mean over i of cos(A_i, B_i)
  other  mean over i != j of cos(A_i, B_j)                 (the baseline: a different outcome)
  top1   how often B_i is the nearest of all B_j to A_i
  coarse / fine: the same cosine on the 8x8 block averages, and on what the block averages leave out.
  nodc   the same cosine after each image's own mean colour (3 numbers) is removed: agreement beyond brightness and tint.

Usage: python make_readers_assets.py COPIER_DIR READERS_DIR OUT.json
READERS_DIR holds readers64_{ve,ve_ffhq,church}.npz, readers_*.json and reader_*.jpg from readers_runs.py --tag _{name}.
"""
import glob, json, os, sys
import numpy as np

cop, rdir, dst = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(f"{cop}/final64.npz")
R = {k: z[k].astype(np.float32).reshape(len(z[k]), 3, 64, 64) for k in ("unet", "copy", "ghost")}
for f in sorted(glob.glob(f"{rdir}/readers64_*.npz")):
    y = np.load(f)
    for k in y.files:
        R[k] = y[k].astype(np.float32).reshape(len(y[k]), 3, 64, 64)
if "nearest" in z.files:                              # the training photo nearest to each network face: the best any photo can do
    R["nearest"] = z["nearest"].astype(np.float32).reshape(len(z["nearest"]), 3, 64, 64)
n = min(len(v) for v in R.values())
R = {k: v[:n] for k, v in R.items()}


def coarse(x):                                       # 8x8 block averages, shape kept
    c = x.reshape(len(x), 3, 8, 8, 8, 8).mean((3, 5))
    return np.repeat(np.repeat(c, 8, 2), 8, 3)


def cosm(a, b):
    a = a.reshape(len(a), -1); b = b.reshape(len(b), -1)
    a = a - a.mean(0); b = b - b.mean(0)
    a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def pair(ka, kb):
    A, B = R[ka], R[kb]
    m = cosm(A, B); off = ~np.eye(n, dtype=bool)
    lo = cosm(coarse(A), coarse(B)); hi = cosm(A - coarse(A), B - coarse(B))
    se = float(np.diag(m).std(ddof=1) / np.sqrt(n))
    nd = cosm(A - A.mean((2, 3), keepdims=True), B - B.mean((2, 3), keepdims=True))
    return {"cos_same": float(np.diag(m).mean()), "cos_same_se": se, "cos_other": float(m[off].mean()),
            "top1": int((m.argmax(1) == np.arange(n)).sum()), "n": int(n),
            "cos_same_low": float(np.diag(lo).mean()), "cos_same_high": float(np.diag(hi).mean()),
            "cos_other_low": float(lo[off].mean()), "cos_other_high": float(hi[off].mean()),
            "cos_same_nodc": float(np.diag(nd).mean()), "cos_other_nodc": float(nd[off].mean()),
            "top1_nodc": int((nd.argmax(1) == np.arange(n)).sum())}


names = {"unet": "DDPM", "copy": "exact minimizer", "ghost": "Gaussian denoiser", "ve": "NCSN++", "ve_ffhq": "NCSN++, FFHQ", "church": "church DDPM"}
order = [("unet", "ve"), ("unet", "ve_ffhq"), ("unet", "ghost"), ("unet", "church"), ("unet", "copy"), ("ve", "ve_ffhq"), ("ve", "ghost"),
         ("ve", "church"), ("ve", "copy"), ("copy", "ghost")]
cj = json.load(open(f"{cop}/copier.json"))
sprite = {"ve": "reader_ve_ve.jpg", "ve_ffhq": "reader_ve_ffhq_ve_ffhq.jpg", "church": "reader_church_church.jpg"}
rows = [("unet", "the trained DDPM (VP, U-Net)", "copier_finals.jpg", 5, 0), ("ve", "NCSN++ (VE), same photos", sprite["ve"], 1, 0),
        ("ve_ffhq", "NCSN++ (VE), other faces: FFHQ", sprite["ve_ffhq"], 1, 0), ("ghost", "the Gaussian denoiser", "copier_finals.jpg", 5, 4),
        ("church", "DDPM trained on churches", sprite["church"], 1, 0), ("copy", "the exact minimizer: a training photo", "copier_finals.jpg", 5, 2)]
out = {"n": int(n), "n_show": int(cj["n_show"]), "pairs": [], "readers": {},
       "rows": [{"key": k, "label": l, "sprite": sp, "rows": r, "row": i} for k, l, sp, r, i in rows if k in R]}
for f in sorted(glob.glob(f"{rdir}/readers_*.json")):
    out["readers"].update(json.load(open(f))["readers"])
for ka, kb in order:
    if ka in R and kb in R:
        d = pair(ka, kb); d.update(a=names[ka], b=names[kb], ka=ka, kb=kb); out["pairs"].append(d)
        print(f"{ka:8s} {kb:8s} same {d['cos_same']:+.3f}±{d['cos_same_se']:.3f} other {d['cos_other']:+.3f} top1 {d['top1']}/{n} coarse {d['cos_same_low']:+.3f} fine {d['cos_same_high']:+.3f} nodc {d['cos_same_nodc']:+.3f} ({d['top1_nodc']}/{n})")
json.dump(out, open(dst, "w"), indent=1)
