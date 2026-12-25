"""usage: size_curve.py <folder with docci and flickr2k> <out.json> <model.joblib>
How often is a real photo called AI, depending on its longer side? Same photos, shrunk to several sizes and saved at JPEG quality 90."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, json, sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import joblib, numpy as np, pandas as pd
from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
cfg = load_config(P / "config_r2_blocks.yaml"); SIDES = (512, 800, 1024, 1280, 1600)  # and the file itself
def one(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); out = {"source": Path(path).parent.name, "file": Path(path).name, "side": max(im.size), "whole": extract_frequency_features(preprocess_image(Path(path).read_bytes(), cfg), cfg, 120, 5)}
    for side in SIDES:
        s = im.copy(); s.thumbnail((side, side), Image.Resampling.LANCZOS); o = io.BytesIO(); s.save(o, "JPEG", quality=90); out[side] = extract_frequency_features(preprocess_image(o.getvalue(), cfg), cfg, 120, 5) if min(s.size) >= 256 else None
    return out
if __name__ == "__main__":
    t = time.time(); files = [str(p) for s in ("docci", "flickr2k") for p in sorted((Path(sys.argv[1]) / s).iterdir())]
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 4))) as pool: r = pd.DataFrame(pool.map(one, files, chunksize=4))
    m = joblib.load(sys.argv[3]); found = {}
    for s, g in r.groupby("source", sort=False):
        called = lambda c: {"photos": int(g[c].notna().sum()), "called_ai": float((m.predict_proba(np.stack(g[c].dropna()))[:, 1] > .5).mean())}
        found[s] = {"median_longer_side": int(g.side.median()), "as it is": called("whole"), **{str(side): called(side) for side in SIDES}}
        print(s, {k: f"{100 * v['called_ai']:.1f}% (n={v['photos']})" for k, v in found[s].items() if isinstance(v, dict)})
    Path(sys.argv[2]).write_text(json.dumps(found, indent=1)); print(round(time.time() - t), "s")
