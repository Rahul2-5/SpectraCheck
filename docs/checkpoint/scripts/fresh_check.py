"""usage: fresh_check.py <folder with one directory per source> <out.json> <name=model.joblib> ...   Images from other public datasets, scored like an upload.
Only for a finished design: the second sample must not guide any choice."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]
import joblib, numpy as np, pandas as pd
from PIL import Image
from scipy.stats import binomtest
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, resave
cfg = load_config(P / "config_r2_blocks.yaml"); LARGE = load_config(P / "app/backend/settings.yaml")["large_image_side"]; AI = {"diffusiondb"}; ORDER = ["coco", "food101", "pets", "flickr2k", "docci", "diffusiondb"]


def one(path):
    b, out = Path(path).read_bytes(), {"source": Path(path).parent.name, "file": Path(path).name}
    try:
        with Image.open(io.BytesIO(b)) as im: out |= {"width": im.width, "height": im.height, "kind": im.format}
        out["as it is"] = extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)
    except ValueError as e: return {**out, "error": str(e)[:60]}
    out["JPEG 85"] = extract_frequency_features(preprocess_image(resave(b, SaveSettings(10**6, 10**6, 85, 2)), cfg), cfg, 120, 5); return out


if __name__ == "__main__":
    t = time.time(); root, target = Path(sys.argv[1]), Path(sys.argv[2]); models = {n: joblib.load(p) for n, p in (a.split("=", 1) for a in sys.argv[3:])}
    files = [str(p) for s in ORDER for p in sorted((root / s).iterdir())]
    with ProcessPoolExecutor(4) as pool: r = pd.DataFrame(pool.map(one, files, chunksize=4))
    skipped = r[r.get("error", pd.Series(index=r.index, dtype=object)).notna()].groupby("source").size().to_dict() if "error" in r else {}; r = r[r["as it is"].notna()].copy(); found = {"skipped_too_small": skipped}
    for how in ("as it is", "JPEG 85"):
        X = np.stack(r[how])
        for n, m in models.items(): r[f"{n} {how}"] = m.predict_proba(X[:, :m.n_features_in_])[:, 1]
    for s, g in r.groupby("source", sort=False):
        big = g[["width", "height"]].max(axis=1) > LARGE; found[s] = {"images": len(g), "class": "ai" if s in AI else "real", "median_longer_side": int(g[["width", "height"]].max(axis=1).median()), "above_the_warning_size": int(big.sum()), "right": {}}
        for column in [c for c in r if c.startswith(tuple(models))]:
            right = (g[column] > .5) == (s in AI); ci = binomtest(int(right.sum()), len(g)).proportion_ci(method="wilson"); found[s]["right"][column] = {"count": int(right.sum()), "share": float(right.mean()), "low": float(ci.low), "high": float(ci.high)}
        print(f"{s:<12} n={len(g):>3} median {found[s]['median_longer_side']:>4} px | " + " | ".join(f"{c} {100 * v['share']:5.1f} ({100 * v['low']:.0f}-{100 * v['high']:.0f})" for c, v in found[s]["right"].items()))
    target.write_text(json.dumps(found, indent=1)); r.drop(columns=["as it is", "JPEG 85"]).to_csv(target.with_suffix(".csv"), index=False); print("skipped", skipped, round(time.time() - t), "s")
