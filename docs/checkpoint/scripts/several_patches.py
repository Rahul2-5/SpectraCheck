"""usage: several_patches.py <model.joblib> <out.json>   Would scoring five patches of an image, and taking the mean, help? Outside images only; for an open question to the team, not for a design choice.
Places: the centre and the four quarter points. Each patch is cut without scaling and goes through the shared preprocessing."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import joblib, numpy as np, pandas as pd
from io import BytesIO; from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
cfg = load_config(P / "config_r2_blocks.yaml"); PLACES = [(.5, .5), (.25, .25), (.25, .75), (.75, .25), (.75, .75)]


def one(path):
    with Image.open(path) as im: im = ImageOps.exif_transpose(im).convert("RGB")
    out = [extract_frequency_features(preprocess_image(Path(path).read_bytes(), cfg), cfg, 120, 5)]  # as the app does it
    for x, y in PLACES:
        l, t = int(x * (im.width - 255)), int(y * (im.height - 255)); b = BytesIO(); im.crop((l, t, l + 256, t + 256)).save(b, "PNG"); out.append(extract_frequency_features(preprocess_image(b.getvalue(), cfg), cfg, 120, 5))
    return np.stack(out)


if __name__ == "__main__":
    t = time.time(); m = joblib.load(sys.argv[1]); seen = pd.read_csv(S / "final2/fresh.csv"); sets = {s: [S / "ds/fresh" / s / f for f in seen[seen.source == s].file] for s in ("diffusiondb", "docci", "coco")}; sets["phone"] = sorted((S / "ds/phone/hdrplus").glob("*.jpg")); res = {}
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 1))) as pool:
        for s, files in sets.items():
            V = np.stack(list(pool.map(one, files, chunksize=4))); p = m.predict_proba(V.reshape(-1, V.shape[-1]))[:, 1].reshape(len(files), 6); ai = s == "diffusiondb"
            right = lambda q: float(((q > .5) == ai).mean()); res[s] = {"images": len(files), "app": right(p[:, 0]), "one of five, mean": float(((p[:, 1:] > .5) == ai).mean()), "mean of five": right(p[:, 1:].mean(1)), "app_max_difference_to_centre": float(np.abs(p[:, 0] - p[:, 1]).max())}
            print(s, res[s], round(time.time() - t), "s", flush=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
