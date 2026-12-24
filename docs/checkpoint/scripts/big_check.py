"""Large real photos through both models, whole and after ordinary shrinking (as phones, messengers and websites do)."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import joblib, numpy as np, pandas as pd
from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
cfg = load_config(P / "config_r2_blocks.yaml"); f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)


def one(path):
    b = Path(path).read_bytes(); im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB"); out = {"source": Path(path).parent.name, "file": Path(path).name, "side": min(im.size), "size": f"{im.width}x{im.height}", "whole": f(b)}
    s = im.copy(); s.thumbnail((640, 640), Image.Resampling.LANCZOS); o = io.BytesIO(); s.save(o, "JPEG", quality=90); out["at 640"] = f(o.getvalue()) if min(s.size) >= 256 else None
    return out


if __name__ == "__main__":
    t = time.time(); files = [str(p) for s in ("docci", "flickr2k") for p in sorted((S / "ds/outside" / s).iterdir())]
    with ProcessPoolExecutor(2) as pool: r = pd.DataFrame(pool.map(one, files, chunksize=4))
    r.to_pickle(S / "official/big.pkl"); models = {"new": joblib.load(S / "drive/r2_blocks/phase6_checkpoints/frequency_svm.joblib"), "old": joblib.load(S / "oldrun/ck/frequency_svm.joblib")}
    for s, g in r.groupby("source", sort=False):
        print(s, len(g), "short side", g.side.min(), "-", g.side.max(), g["size"].value_counts().head(3).to_dict())
        for kind in ("whole", "at 640"):
            h = g[g[kind].notna()]; X = np.stack(h[kind]); print("   real photos kept,", kind, {n: f"{100 * (m.predict_proba(X if n == 'new' else X[:, :68])[:, 1] <= .5).mean():.1f}%" for n, m in models.items()}, f"n={len(h)}")
    print(round(time.time() - t), "s")
