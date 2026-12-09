"""Turn the start test (start_test.py) into site/assets/start.json, with bootstrap standard errors.

Usage: python make_start_assets.py RUN_DIR OUT.json [DATA.npy]
With DATA.npy (the uint8 photos), also writes the mean squared norm of a photo, for the prior-mismatch bound.
"""
import json, sys
import numpy as np

run, dst = sys.argv[1], sys.argv[2]
z = np.load(f"{run}/final64.npz")
rep = json.load(open(f"{run}/report.json"))
rng = np.random.default_rng(0)


def stats(f, m=None):
    f = f.astype(np.float32)
    if m:
        f = f[:m]
    b = f.reshape(len(f), -1).mean(1); g = f[:, 1].reshape(len(f), -1).mean(1)
    idx = rng.integers(0, len(f), size=(2000, len(f)))
    return {"n": int(len(f)), "brightness_mean": float(b.mean()), "brightness_mean_se": float(b[idx].mean(1).std()),
            "brightness_sd": float(b.std(ddof=1)), "brightness_sd_se": float(b[idx].std(1, ddof=1).std()),
            "channel_mean": [float(f[:, c].mean()) for c in range(3)], "green_mean_se": float(g[idx].mean(1).std())}


out = {"abar_T": rep["abar_T"], "data": stats(z["data64"]), "runs": {}, "first64": {}}
for k in z.files:
    if k in ("data64", "photo", "flip"):
        continue
    out["runs"][k] = stats(z[k])
    out["first64"][k] = stats(z[k], 64)          # the same 64 outcomes that the 1,000-step runs use
if len(sys.argv) > 3:
    raw = np.load(sys.argv[3], mmap_mode="r"); tot = 0.0
    for k in range(0, raw.shape[0], 500):
        tot += float(((raw[k:k + 500].astype(np.float32) / 127.5 - 1).astype(np.float64) ** 2).sum())
    out["mean_sq_norm"] = tot / raw.shape[0]; out["mean_sq_norm_n"] = int(raw.shape[0])
json.dump(out, open(dst, "w"), indent=1)
for k, v in [("data", out["data"])] + list(out["runs"].items()):
    print(f"{k:18s} n={v['n']:4d} mean {v['brightness_mean']:+.3f}±{v['brightness_mean_se']:.3f} sd {v['brightness_sd']:.3f}±{v['brightness_sd_se']:.3f} green {v['channel_mean'][1]:+.3f}±{v['green_mean_se']:.3f}")
print("first 64 outcomes only:")
for k, v in out["first64"].items():
    print(f"{k:18s} n={v['n']:4d} mean {v['brightness_mean']:+.3f}±{v['brightness_mean_se']:.3f} sd {v['brightness_sd']:.3f}±{v['brightness_sd_se']:.3f} green {v['channel_mean'][1]:+.3f}±{v['green_mean_se']:.3f}")
