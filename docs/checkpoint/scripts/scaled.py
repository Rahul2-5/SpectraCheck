"""usage: scaled.py <part 0..3>   Resized versions of every TRAINING image, both classes: random factor saved for the web (training), 0.75x and 1.5x saved at quality 90 (yardstick)."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, sys, time; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
cfg = load_config(P / "config_r2_blocks.yaml"); D = Path("/content/drive/MyDrive/aidetect/r2/data"); f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5); RS = Image.Resampling
m = pd.read_csv(D / "audit/active_manifest.csv").merge(pd.read_csv(D / "splits.csv")[["id", "split"]], on="id"); m = m[m.split == "train"].sort_values("id").reset_index(drop=True); part = int(sys.argv[1]); t = time.time(); rows = []
def saved(im, q, sub): o = io.BytesIO(); im.save(o, "JPEG", quality=q, subsampling=sub); return f(o.getvalue())
for k, r in m.iloc[part::4].iterrows():
    rng = np.random.default_rng([42, 9, k]); im = ImageOps.exif_transpose(Image.open(D / r.rel_path)).convert("RGB"); low = 256 / min(im.size); out = {"id": r.id, "label": r.label}
    z = float(np.exp(rng.uniform(np.log(max(.6, low)), np.log(2.)))); size = [max(256, round(s * z)) for s in im.size]; w = im.resize(size, [RS.BILINEAR, RS.BICUBIC, RS.LANCZOS][int(rng.integers(3))]); x, y = (int(rng.integers(s - 255)) for s in w.size)
    out["web"] = saved(w.crop((x, y, x + 256, y + 256)), int(rng.integers(60, 96)), 2); out["factor"] = z
    out["down"] = saved(im.resize([round(s * .75) for s in im.size], RS.LANCZOS), 90, 2) if min(im.size) * .75 >= 256 else None
    out["up"] = saved(im.resize([round(s * 1.5) for s in im.size], RS.BICUBIC), 90, 2); rows.append(out)
pd.DataFrame(rows).to_pickle(S / f"official/scaled_{part}.pkl"); print(part, len(rows), round(time.time() - t), "s")
