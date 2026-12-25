"""usage: phone_check.py <folder of photos> <out.json> <name=model.joblib> ...
Real phone photos, scored like an upload: as they are, and shrunk to several sizes (JPEG quality 90). Descriptive; the design was already final."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, json, sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]
import joblib, numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy.stats import binomtest
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, resave
cfg = load_config(P / "config_r2_blocks.yaml"); SIDES = (2048, 1600, 1024, 512); f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)
def one(path):
    b = Path(path).read_bytes(); im = Image.open(io.BytesIO(b)); out = {"file": Path(path).name, "width": im.width, "height": im.height, "as it is": f(b), "JPEG 85": f(resave(b, SaveSettings(10**6, 10**6, 85, 2)))}; im = ImageOps.exif_transpose(im).convert("RGB")
    for side in SIDES:
        s = im.copy(); s.thumbnail((side, side), Image.Resampling.LANCZOS); o = io.BytesIO(); s.save(o, "JPEG", quality=90); out[str(side)] = f(o.getvalue()) if min(s.size) >= 256 else None
    return out
if __name__ == "__main__":
    t = time.time(); files = sorted(map(str, Path(sys.argv[1]).glob("*.jpg"))); models = {n: joblib.load(p) for n, p in (a.split("=", 1) for a in sys.argv[3:])}
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 4))) as pool: r = pd.DataFrame(pool.map(one, files, chunksize=4))
    found = {"photos": len(r), "median_longer_side": int(r[["width", "height"]].max(axis=1).median())}
    for how in ("as it is", "JPEG 85", *map(str, SIDES)):
        g = r[how].dropna()
        for n, m in models.items():
            p = m.predict_proba(np.stack(g)[:, :m.n_features_in_])[:, 1]; r.loc[g.index, f"{n} {how}"] = p; k = int((p > .5).sum()); ci = binomtest(k, len(p)).proportion_ci(method="wilson")
            found.setdefault(n, {})[how] = {"photos": len(p), "called_ai": k / len(p), "low": float(ci.low), "high": float(ci.high), "called_ai_above_95": int((p > .95).sum()), "called_ai_at_most_80": int(((p > .5) & (p <= .8)).sum())}
    for n in models: print(n, {h: f"{100*v['called_ai']:.1f}% ({100*v['low']:.0f}-{100*v['high']:.0f}), sure {v['called_ai_above_95']}" for h, v in found[n].items()})
    Path(sys.argv[2]).write_text(json.dumps(found, indent=1)); r.drop(columns=["as it is", "JPEG 85", *map(str, SIDES)]).to_csv(sys.argv[2].replace(".json", ".csv"), index=False); print(found["photos"], "photos, longer side", found["median_longer_side"], "|", round(time.time() - t), "s")
