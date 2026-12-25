"""More features for the 'saved twice' question. TRAINING images only. usage: twice_feats2.py
first: the whole image is saved like a random real training photo, then cropped and saved like the website copy (the history a real photo's copy has). patch_first: the website patches likewise.
crop90: the whole image at JPEG 90, then a random crop of 400 to 480 pixels saved at JPEG 80. Same random draws as twice_feats.py, so only the order of the crop and the first save differs."""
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
    return kind, i, f(resave(resave(b, SaveSettings(BIG, BIG, first.quality, first.subsampling)), k))


if __name__ == "__main__":
    t = time.time(); rows = pd.read_csv(data / "audit/active_manifest.csv").merge(pd.read_csv(data / "splits.csv")[["id", "split"]], on="id"); rows = rows[rows.split == "train"].sort_values("id"); assert len(rows) == 3500 and set(rows.split) == {"train"}
    photos = training_photo_settings(rows, data); rng = np.random.default_rng([42, 99]); draw = lambda: photos[int(rng.integers(len(photos)))]
    web = plan_copies("train_web", rows.id, photos, cfg).settings; prow, patches = plan_patches(rows, cfg); rel = rows.set_index("id").rel_path
    jobs = [("first", i, rel[i], web[i], draw()) for i in rows.id] + [("patch_first", i, r, patches.settings[i], draw()) for i, r in zip(prow.id, prow.rel_path) if patches.settings[i].quality is not None]
    spot = np.random.default_rng([42, 100]); at = lambda: SaveSettings(int(spot.integers(400, 481)), int(spot.integers(400, 481)), 80, 2, (float(spot.random()), float(spot.random())))
    jobs += [("crop90", i, rel[i], at(), SaveSettings(BIG, BIG, 90, 2)) for i in rows.id]
    with ProcessPoolExecutor(4) as pool: out = pd.DataFrame(pool.map(one, jobs, chunksize=16), columns=["kind", "id", "v"])
    out.to_pickle(S / "twice2.pkl"); print(out.kind.value_counts().to_dict(), round(time.time() - t), "s")
