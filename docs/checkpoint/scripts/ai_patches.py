"""One more random 256x256 patch per AI TRAINING image, as it is and saved like a website; and photo-style saves for the large real patches."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
cfg = load_config(P / "config_r2_blocks.yaml"); D = Path("/content/drive/MyDrive/aidetect/r2/data"); f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)
def one(job):
    k, r = job; rng = np.random.default_rng([42, 7, k]); im = ImageOps.exif_transpose(Image.open(D / r["rel_path"])).convert("RGB"); x, y = int(rng.integers(im.width - 255)), int(rng.integers(im.height - 255))
    c = im.crop((x, y, x + 256, y + 256)); a, b = io.BytesIO(), io.BytesIO(); c.save(a, "PNG"); c.save(b, "JPEG", quality=int(rng.integers(60, 96)), subsampling=2); return {"id": r["id"], "raw": f(a.getvalue()), "web": f(b.getvalue())}
if __name__ == "__main__":
    t = time.time(); m = pd.read_csv(D / "audit/active_manifest.csv").merge(pd.read_csv(D / "splits.csv")[["id", "split"]], on="id"); m = m[(m.split == "train") & (m.label == 1)].sort_values("id")
    with ProcessPoolExecutor(4) as pool: r = pd.DataFrame(pool.map(one, enumerate(m[["id", "rel_path"]].to_dict("records")), chunksize=16))
    r.to_pickle(S / "official/ai_patches.pkl"); print(len(r), "AI patches", round(time.time() - t), "s")
