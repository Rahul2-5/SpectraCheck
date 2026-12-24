"""Features of random 256x256 patches from the large real TRAINING photos: as they are, and saved like a website."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, sys, time; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
cfg = load_config(P / "config_r2_blocks.yaml"); D = Path("/content/drive/MyDrive/aidetect/r2/data"); f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)
m = pd.read_csv(D / "audit/active_manifest.csv").merge(pd.read_csv(D / "splits.csv")[["id", "split"]], on="id"); m = m[(m.split == "train") & (m.label == 0)]; m = m[m[["source_width", "source_height"]].min(axis=1) > 520].sort_values("id")
rng = np.random.default_rng(42); rows, t = [], time.time(); per = 18
for r in m.itertuples():
    im = ImageOps.exif_transpose(Image.open(D / r.rel_path)).convert("RGB")
    for _ in range(per):
        x, y = int(rng.integers(im.width - 255)), int(rng.integers(im.height - 255)); c = im.crop((x, y, x + 256, y + 256)); a, b = io.BytesIO(), io.BytesIO()
        c.save(a, "PNG"); c.save(b, "JPEG", quality=int(rng.integers(60, 96)), subsampling=2); rows.append({"id": r.id, "raw": f(a.getvalue()), "web": f(b.getvalue())})
pd.DataFrame(rows).to_pickle(S / "official/patches.pkl"); print(len(rows), "patches from", len(m), "photos", round(time.time() - t), "s")
