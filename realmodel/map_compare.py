"""Compare maps of the training photos that map_runs.py made with different encoders.

Each NAME=DIR names one run of map_runs.py (DIR holds emb.npy, wall.json and assets/floor.bin). All runs
must come from the same DUMP.npz, so the pixel-space weights are identical and only the layout differs.
Per run, over the outcomes:

  spread_at_100      spread on the map of the photos that carry the average when N_eff is nearest 100,
                     as a share of the whole training set's spread (smaller: they sit together)
  agree_emb, _map    for the same photos, their weighted mean percentile of nearness to the photo the average
                     ends on, in the encoder's cosine and on the map (0.5: no better than random photos, 1: nearest)
  knn15_kept         share of a photo's 15 nearest photos in the encoder that are among its 15 nearest on the map
  filled_cells       share of a 32 x 32 grid over the map's bounding box that holds at least 3 photos
  exact_path, jumps  length of the weighted average's path on the floor, and its steps longer than 0.3
  net_*              the network's final face: cosine to the nearest training photo, distance to the nearest dot
                     as a multiple of the photos' median nearest-dot distance, distance to the average's end

Writes OUT/compare.json and OUT/floor_NAME.png (the floor with the same 700 photos drawn on every map).

Usage: python map_compare.py DATA.npy DUMP.npz OUT NAME=DIR [NAME=DIR ...]
"""
import json, math, os, sys
import numpy as np, torch
from PIL import Image

data, dump, out, runs = sys.argv[1], sys.argv[2], sys.argv[3], [r.split("=", 1) for r in sys.argv[4:]]
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
d = np.load(dump); NI, wf, win = int(d["ni"]), d["wf"], d["win"]
raw = np.load(data, mmap_mode="r")
N, S = wf.shape[:2]
rng = np.random.default_rng(0)
show, samp = rng.permutation(NI)[:min(NI, 700)], rng.permutation(NI)[:min(NI, 2000)]
med = lambda v: round(float(np.median(v)), 4)
rngs = lambda v: [round(float(np.min(v)), 4), med(v), round(float(np.max(v)), 4)]
res = {}
for name, D in runs:
    E = torch.from_numpy(np.load(f"{D}/emb.npy")).to(dev)
    W = json.load(open(f"{D}/wall.json")); O = W["outcomes"]; F = W["floor"]
    FL = torch.from_numpy(np.fromfile(f"{D}/assets/floor.bin", dtype="<u2").reshape(-1, 2).astype(np.float64) / 32767.5 - 1).to(dev)
    assert len(O) == N and FL.shape[0] == NI and E.shape[0] == NI
    r = {"model": F["model"], "spread_at_100": [], "agree_emb": [], "agree_map": [], "exact_path": [], "jumps": [], "net_path": [], "blue_from_t": []}
    sharp = min(o["map"]["netfinal_cos"] for o in O)
    for i, o in enumerate(O):
        k = min(range(S), key=lambda k: abs(math.log(o["neff"][k]) - math.log(100)))
        r["spread_at_100"].append(o["map"]["spread"][k])
        j = int(win[i]) % NI
        w = torch.from_numpy(wf[i, k].astype(np.float64)).to(dev); w[j] = 0; w = w / w.sum()
        for key, near in (("agree_emb", E @ E[j]), ("agree_map", -((FL - FL[j]) ** 2).sum(1))):
            pct = near.argsort().argsort().double() / (NI - 1)       # 1: the nearest photo to the one the average ends on
            r[key].append(float((w * pct).sum()))
        ex = np.array(o["map"]["exact"]); st = np.sqrt((np.diff(ex, axis=0) ** 2).sum(1))
        r["exact_path"].append(float(st.sum())); r["jumps"].append(int((st > 0.3).sum()))
        kb = next((q for q in range(S) if o["map"]["net_cos"][q] >= sharp), S - 1); nt = np.array(o["map"]["net"])[kb:]
        r["net_path"].append(float(np.sqrt((np.diff(nt, axis=0) ** 2).sum(1)).sum())); r["blue_from_t"].append(W["ts"][kb])
    Es, Fs = E[torch.from_numpy(samp).to(dev)], FL[torch.from_numpy(samp).to(dev)]
    ne = (Es @ E.T).topk(16, dim=1).indices[:, 1:]; nm = torch.cdist(Fs, FL).topk(16, dim=1, largest=False).indices[:, 1:]
    kept = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / 15 for a, b in zip(ne.cpu(), nm.cpu())]))
    f = FL.cpu().numpy(); lo, hi = f.min(0), f.max(0)
    g = np.minimum(31, ((f - lo) / (hi - lo) * 32).astype(int)); cells = np.bincount(g[:, 0] * 32 + g[:, 1], minlength=1024)
    summ = {"model": F["model"], "spread_at_100": rngs(r["spread_at_100"]), "agree_emb": rngs(r["agree_emb"]), "agree_map": rngs(r["agree_map"]),
            "knn15_kept": round(kept, 4), "filled_cells": round(float((cells >= 3).mean()), 4), "floor_half_height": round(float(np.abs(f[:, 1]).max()), 3),
            "exact_path": rngs(r["exact_path"]), "jumps_total": int(sum(r["jumps"])), "net_path": rngs(r["net_path"]), "blue_from_t": r["blue_from_t"],
            "exact_gap_max": max(o["map"]["exact_gap"] for o in O),
            "net_final_cos": rngs([o["map"]["netfinal_cos"] for o in O]), "train_nn_cos_median": F["train_nn_cos_median"], "train_nn_cos_p10_p90": F["train_nn_cos_p10_p90"],
            "net_gap_over_train_gap": rngs([o["map"]["netfinal_gap"] / F["train_nn_gap_median"] for o in O]),
            "end_to_end": rngs([math.dist(o["map"]["netfinal"], o["map"]["photo"]) for o in O]),
            "net_nearest": [o["map"]["netfinal_nearest"] for o in O], "per_start": r}
    res[name] = summ
    print(name, json.dumps({k: v for k, v in summ.items() if k not in ("per_start", "net_nearest")}), flush=True)
    # the floor, y up, with the same photos on every map
    Wd = 1800; sc = (Wd - 80) / 2; Hd = int(2 * sc * np.abs(f[:, 1]).max()) + 80
    im = np.full((Hd, Wd, 3), 8, np.uint8)
    px = np.clip((40 + (f[:, 0] + 1) * sc).astype(int), 1, Wd - 2); py = np.clip((Hd / 2 - f[:, 1] * sc).astype(int), 1, Hd - 2)
    for dx in (0, 1):
        for dy in (0, 1):
            im[py + dy, px + dx] = 120
    im = Image.fromarray(im)
    for q in show:
        t = Image.fromarray(np.array(raw[int(q)])).resize((34, 34), Image.BILINEAR); im.paste(t, (int(px[q]) - 17, int(py[q]) - 17))
    im.save(f"{out}/floor_{name}.png")
names = [n for n, _ in runs]
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        same = sum(x == y for x, y in zip(res[names[a]]["net_nearest"], res[names[b]]["net_nearest"]))
        res[f"same_nearest_photo_{names[a]}_{names[b]}"] = same; print("network faces with the same nearest training photo,", names[a], names[b], ":", same, "of", N)
json.dump(res, open(f"{out}/compare.json", "w"), indent=1)
