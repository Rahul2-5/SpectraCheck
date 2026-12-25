"""Features for the second 'saved twice' question: what if the first save also has a website quality? TRAINING images only. usage: twice_feats3.py
web2: the website copy, saved at another random website quality first (same crop, so the 8 x 8 grids line up). patch_web2: the website patches likewise.
whole2: the whole image saved at two random qualities from 70 to 95, for checking only."""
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
    return kind, i, f(resave(resave(b, k._replace(quality=first)), SaveSettings(BIG, BIG, k.quality, k.subsampling)))


if __name__ == "__main__":
    t = time.time(); rows = pd.read_csv(data / "audit/active_manifest.csv").merge(pd.read_csv(data / "splits.csv")[["id", "split"]], on="id"); rows = rows[rows.split == "train"].sort_values("id"); assert len(rows) == 3500 and set(rows.split) == {"train"}
    photos = training_photo_settings(rows, data); rng = np.random.default_rng([42, 101]); draw = lambda lo=60: int(rng.integers(lo, 96))
    web = plan_copies("train_web", rows.id, photos, cfg).settings; prow, patches = plan_patches(rows, cfg); rel = rows.set_index("id").rel_path
    jobs = [("web2", i, rel[i], web[i], draw()) for i in rows.id] + [("patch_web2", i, r, patches.settings[i], draw()) for i, r in zip(prow.id, prow.rel_path) if patches.settings[i].quality is not None]
    jobs += [("whole2", i, rel[i], SaveSettings(BIG, BIG, draw(70), 2), draw(70)) for i in rows.id]
    with ProcessPoolExecutor(4) as pool: out = pd.DataFrame(pool.map(one, jobs, chunksize=16), columns=["kind", "id", "v"])
    out.to_pickle(S / "twice3.pkl"); print(out.kind.value_counts().to_dict(), round(time.time() - t), "s")
