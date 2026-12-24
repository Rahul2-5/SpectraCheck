"""usage: outside_check.py <new model> <old model>   Images from other public sources, scored like an upload. Describes limits; decides nothing."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import io, joblib, numpy as np, pandas as pd
from PIL import Image
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, resave
cfg = load_config(P / "config_r2_blocks.yaml")


def one(path):
    b = Path(path).read_bytes()
    try:
        with Image.open(io.BytesIO(b)) as im: size, kind = im.size, im.format
        v = extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)
    except ValueError as e: return {"source": Path(path).parent.name, "file": Path(path).name, "error": str(e)[:60]}
    w = extract_frequency_features(preprocess_image(resave(b, SaveSettings(10**6, 10**6, 85, 2)), cfg), cfg, 120, 5)
    return {"source": Path(path).parent.name, "file": Path(path).name, "width": size[0], "height": size[1], "kind": kind, "v": v, "w": w}


if __name__ == "__main__":
    t = time.time(); store = S / "official/outside.pkl"
    if len(sys.argv) == 1:
        files = [str(p) for s in ("coco", "food101", "pets", "diffusiondb") for p in sorted((S / "ds/outside" / s).iterdir())]
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 2))) as pool: r = pd.DataFrame(pool.map(one, files, chunksize=8))
        r.to_pickle(store); print(len(r), "images;", "skipped:", r[r.error.notna()].groupby(["source", "error"]).size().to_dict() if "error" in r else 0, round(time.time() - t), "s"); sys.exit()
    r = pd.read_pickle(store); r = r[r.v.notna()].copy(); X, W = np.stack(r.v), np.stack(r.w); new, old = joblib.load(sys.argv[1]), joblib.load(sys.argv[2])
    r["new"], r["old"], r["new85"] = new.predict_proba(X)[:, 1], old.predict_proba(X[:, :68])[:, 1], new.predict_proba(W)[:, 1]
    r["short side"] = r[["width", "height"]].min(axis=1)
    found = {}
    for s, g in r.groupby("source", sort=False):
        ai = s == "diffusiondb"; square = g[(g.width == 512) & (g.height == 512)]
        right = {k: float(((g[k] > .5) == ai).mean()) for k in ("new", "old", "new85")}
        found[s] = {"images": len(g), "right": right, "images_512": len(square), "right_512": {k: float(((square[k] > .5) == ai).mean()) if len(square) else None for k in ("new", "old", "new85")}}
        print(f"{s:<12} n={len(g):>3} short side {g['short side'].min():.0f}-{g['short side'].max():.0f} | correct: new {100*right['new']:5.1f}%  old {100*right['old']:5.1f}%  new after JPEG 85 {100*right['new85']:5.1f}% | 512x512 only (n={len(square)}):", {k: round(100 * v, 1) if v is not None else None for k, v in found[s]["right_512"].items()})
    (S / "official/outside.json").write_text(json.dumps(found, indent=1))
    r.drop(columns=["v", "w"]).to_csv(S / "official/outside.csv", index=False); print(round(time.time() - t), "s")
