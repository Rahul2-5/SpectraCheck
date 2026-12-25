"""Features for the 'saved twice' question. TRAINING images only. usage: twice_feats.py
twice: the website copy, but saved like a random real training photo first (same crop). ninety: the whole image at JPEG 90, then 80. patch: the website patches, saved like a photo first."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]; S = Path("/tmp/claude-0/s/794284144744/scratchpad"); D = Path("/content/drive/MyDrive/aidetect"); data = D / "r2/data"
import numpy as np, pandas as pd
from aidetect.feature_extraction import training_photo_settings
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, plan_copies, plan_patches, resave
cfg = load_config(P / "config_r2_blocks.yaml"); f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5); BIG = 10**6


def one(job):
    kind, i, rel, k, first = job; b = (data / rel).read_bytes()
    if kind == "ninety": b = resave(resave(b, SaveSettings(BIG, BIG, 90, 2)), SaveSettings(BIG, BIG, 80, 2))
    else: b = resave(resave(b, k._replace(quality=first.quality, subsampling=first.subsampling)), SaveSettings(BIG, BIG, k.quality, k.subsampling))
    return kind, i, f(b)


if __name__ == "__main__":
    t = time.time(); rows = pd.read_csv(data / "audit/active_manifest.csv").merge(pd.read_csv(data / "splits.csv")[["id", "split"]], on="id"); rows = rows[rows.split == "train"].sort_values("id"); assert len(rows) == 3500 and set(rows.split) == {"train"}
    photos = training_photo_settings(rows, data); rng = np.random.default_rng([42, 99]); draw = lambda: photos[int(rng.integers(len(photos)))]
    web = plan_copies("train_web", rows.id, photos, cfg).settings; prow, patches = plan_patches(rows, cfg); rel = rows.set_index("id").rel_path
    jobs = [("twice", i, rel[i], web[i], draw()) for i in rows.id] + [("patch", i, r, patches.settings[i], draw()) for i, r in zip(prow.id, prow.rel_path) if patches.settings[i].quality is not None] + [("ninety", i, rel[i], None, None) for i in rows.id]
    with ProcessPoolExecutor(4) as pool: out = pd.DataFrame(pool.map(one, jobs, chunksize=16), columns=["kind", "id", "v"])
    out.to_pickle(S / "twice.pkl"); print(out.kind.value_counts().to_dict(), "photo qualities:", np.percentile([p.quality for p in photos], [0, 10, 50, 90, 100]).tolist(), round(time.time() - t), "s")
