"""The map of scene 1: the training photos laid out by UMAP on the embeddings of an image encoder (SigLIP2 on the page).

The encoder only arranges the photos. Every quantity the page reports (the weights, the weighted
average, copy or not) stays in pixel space and comes from wall_runs.py and copier_runs.py.

  floor         UMAP (cosine distance, fixed seed) of the encoder's embeddings of the NI training photos
  exact path    at every stop the weight-weighted centre of the dots, with the exact pixel-space weights
                of the minimizer (a mirror's weight counts for its photo). It ends on one dot when the
                weights collapse onto one photo.
  network path  the network's guess at every stop, embedded by the same encoder and placed by UMAP's transform.
                Early guesses are blurry averages, which the encoder was not trained on; "net_cos" (the
                cosine to the nearest training photo) is written so the page can mark that part.

Reads DUMP.npz and WALL.json written by `wall_runs.py ... --dump DUMP.npz`, and writes
  OUT/wall.json         WALL.json with each outcome's "map" replaced, and a top-level "floor"
  OUT/assets/floor.bin  the NI positions as uint16 pairs (x, y), each mapped from [-1, 1]
  OUT/emb.npy           the embeddings (not for the page)

--model takes a transformers name (SigLIP2: the pooled image feature; DINOv2: the CLS token) or "timm:NAME"
(DINOv3 from timm: the CLS token). Photos go in at 256 px with the encoder's own mean and std.

Usage: python map_runs.py DATA.npy DUMP.npz WALL.json OUT [--preflight] [--model NAME]
"""
import argparse, json, os, time
import numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("dump"); p.add_argument("wall"); p.add_argument("out")
p.add_argument("--preflight", action="store_true"); p.add_argument("--model", default="google/siglip2-base-patch16-256")
p.add_argument("--neighbors", type=int, default=15); p.add_argument("--min-dist", type=float, default=0.1); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
os.makedirs(f"{a.out}/assets", exist_ok=True)
torch.set_grad_enabled(False)
dev = "cpu" if a.preflight else "cuda"
t0 = time.time()
log = lambda *s: print(*s, "| sec", round(time.time() - t0), flush=True)

if a.model.startswith("timm:"):
    import timm
    model = timm.create_model(a.model[5:], pretrained=True, num_classes=0).to(dev).eval()
    MEAN, STD = model.pretrained_cfg["mean"], model.pretrained_cfg["std"]
    feat = lambda x: model.forward_features(x)[:, 0]                # the CLS token after the last norm
else:
    from transformers import AutoModel, AutoImageProcessor
    model = AutoModel.from_pretrained(a.model).to(dev).eval()
    pr = AutoImageProcessor.from_pretrained(a.model); MEAN, STD = pr.image_mean, pr.image_std

    def feat(x):
        f = model.get_image_features(pixel_values=x) if hasattr(model, "get_image_features") else model(pixel_values=x).pooler_output
        return f if torch.is_tensor(f) else f.pooler_output
MEAN, STD = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (MEAN, STD))
d = np.load(a.dump)
NI, wf, keep, win, pos, x0n, xn = int(d["ni"]), d["wf"], d["keep"], d["win"], d["pos"], d["x0n"], d["xn"]
raw = np.load(a.data, mmap_mode="r")
N, S = wf.shape[:2]
log("dump", wf.shape, x0n.shape, "photos", NI)


def embed(u8):
    """(B, 256, 256, 3) uint8 -> unit vectors. For SigLIP2 (mean 0.5, std 0.5) the input is x / 127.5 - 1."""
    out = []
    for k in range(0, len(u8), 200):
        x = (torch.from_numpy(np.ascontiguousarray(u8[k:k + 200])).to(dev).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        out.append(torch.nn.functional.normalize(feat(x).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


E = embed(raw[:NI]); np.save(f"{a.out}/emb.npy", E)
En, Ef = embed(x0n.reshape(-1, 256, 256, 3)), embed(xn)             # the network's guesses (stops x outcomes) and final faces
log("embedded", E.shape, En.shape, Ef.shape)

import umap
red = umap.UMAP(n_neighbors=min(a.neighbors, NI - 1), min_dist=a.min_dist, metric="cosine", random_state=a.seed)
Y = red.fit_transform(E)
log("umap fit", Y.shape)
Yn = red.transform(np.concatenate([En, Ef]))
log("umap transform", Yn.shape)
lo, hi = Y.min(0), Y.max(0)
nz = lambda v: (v - (lo + hi) / 2) / ((hi - lo).max() / 2)          # the longer side of the floor becomes [-1, 1]
FL, Pn, Pf = nz(Y).astype(np.float64), nz(Yn[:S * N]).reshape(S, N, 2), nz(Yn[S * N:])

Et = torch.from_numpy(E).to(dev)
cosn = (torch.from_numpy(En).to(dev) @ Et.T).max(1).values.reshape(S, N).cpu().numpy()
cf = torch.from_numpy(Ef).to(dev) @ Et.T
cosf, nnf = cf.max(1).values.cpu().numpy(), cf.argmax(1).cpu().numpy()
sub = np.random.default_rng(0).permutation(NI)[:min(NI, 2000)]
ct = Et[torch.from_numpy(sub).to(dev)] @ Et.T
ct[torch.arange(len(sub)), torch.from_numpy(sub).to(dev)] = -1
train_nn = ct.max(1).values.cpu().numpy()                           # each sampled photo's cosine to its nearest other photo
tot = np.sqrt(((FL - FL.mean(0)) ** 2).sum(1).mean())
gap = lambda q: float(np.sqrt(((FL - q) ** 2).sum(1)).min())        # distance on the map to the nearest dot

W = json.load(open(a.wall))
K = keep.shape[1]
assert len(W["outcomes"]) == N and len(W["stops"]) == S and W["cols"] * W["rows"] == K
r4 = lambda t: [[round(float(u), 4) for u in row] for row in t]
for i, O in enumerate(W["outcomes"]):
    xy = np.zeros((K, 2)); xy[pos] = FL[keep[i] % NI]
    w = wf[i].astype(np.float64); w = w / w.sum(1, keepdims=True)
    ex = w @ FL                                                     # (stops, 2)
    spread = [float(np.sqrt((w[s] * ((FL - ex[s]) ** 2).sum(1)).sum()) / tot) for s in range(S)]
    O["map"] = {"xy": r4(xy), "exact": r4(ex), "net": r4(Pn[:, i]), "photo": r4(FL[win[i] % NI][None])[0], "netfinal": r4(Pf[i][None])[0],
                "spread": [round(v, 4) for v in spread], "net_cos": [round(float(v), 4) for v in cosn[:, i]],
                "netfinal_cos": round(float(cosf[i]), 4), "netfinal_nearest": int(nnf[i]), "netfinal_gap": round(gap(Pf[i]), 5), "exact_gap": round(gap(ex[-1]), 5)}
    log("outcome", i, "spread", [round(v, 2) for v in spread[::5]], "net cos", [round(float(v), 2) for v in cosn[::5, i]], "final cos", round(float(cosf[i]), 3),
        "gap net", round(gap(Pf[i]), 4), "gap exact", round(gap(ex[-1]), 5))
nn_gap = np.sort(np.sqrt(((FL[sub][:, None] - FL[None]) ** 2).sum(-1)), 1)[:, 1]
W["floor"] = {"file": "floor.bin", "n": NI, "model": a.model, "umap": {"n_neighbors": a.neighbors, "min_dist": a.min_dist, "metric": "cosine", "seed": a.seed},
              "train_nn_cos_median": round(float(np.median(train_nn)), 4), "train_nn_cos_p10_p90": [round(float(np.percentile(train_nn, q)), 4) for q in (10, 90)],
              "train_nn_gap_median": round(float(np.median(nn_gap)), 5), "elapsed_s": round(time.time() - t0, 1)}
(np.clip((FL + 1) / 2, 0, 1) * 65535).round().astype("<u2").tofile(f"{a.out}/assets/floor.bin")
json.dump(W, open(f"{a.out}/wall.json", "w"))
log("wrote", a.out, W["floor"], "(preflight)" if a.preflight else "")
