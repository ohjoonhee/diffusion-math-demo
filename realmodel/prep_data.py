"""Decode the CelebA-HQ 256 parquet copy into one uint8 array (N,256,256,3) and report brightness statistics.
Usage: python prep_data.py data/celebahq256 data/celebahq256_u8.npy"""
import glob, io, json, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{src}/data/train-*.parquet")) + sorted(glob.glob(f"{src}/data/validation-*.parquet"))
n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.uint8, shape=(n, 256, 256, 3))
labels = np.zeros(n, np.int8); i = 0
for f in files:
    pf = pq.ParquetFile(f)
    for b in pf.iter_batches(batch_size=500):
        d = b.to_pydict()
        for im, lab in zip(d["image"], d["label"]):
            a = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
            assert a.shape == (256, 256, 3), a.shape
            out[i] = a; labels[i] = lab; i += 1
    print(f, i, flush=True)
out.flush(); np.save(dst.replace(".npy", "_labels.npy"), labels)
m = np.array([out[k:k + 1000].reshape(-1, 256 * 256 * 3).mean(1, dtype=np.float64) for k in range(0, n, 1000)]).reshape(-1) if n % 1000 == 0 else None
m = m / 127.5 - 1
rep = {"n": int(n), "brightness_mean": float(m.mean()), "brightness_sd": float(m.std(ddof=1))}
json.dump(rep, open(dst.replace(".npy", "_stats.json"), "w")); print(rep)
