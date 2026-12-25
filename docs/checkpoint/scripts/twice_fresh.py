"""usage: twice_fresh.py <out.json> <name=model.joblib> ...   Outside images saved twice (JPEG 90, then 80), like a picture that was downloaded and shared again. Fresh sample; descriptive."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
import joblib, numpy as np
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, resave
cfg = load_config(P / "config_r2_blocks.yaml"); B = 10**6; f = lambda b: extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)
def one(p): return f(resave(resave(p.read_bytes(), SaveSettings(B, B, 90, 2)), SaveSettings(B, B, 80, 2)))
if __name__ == "__main__":
    import pandas as pd; seen = pd.read_csv(S / "final2/fresh.csv"); found = {}
    for s in ("coco", "food101", "pets", "diffusiondb"):
        files = [S / "ds/fresh" / s / n for n in seen[seen.source == s].file]
        with ProcessPoolExecutor(int(os.environ.get("PROCS", 4))) as pool: X = np.stack(list(pool.map(one, files, chunksize=8)))
        for a in sys.argv[2:]: n, path = a.split("=", 1); m = joblib.load(path); found.setdefault(s, {"images": len(files)})[n] = float(((m.predict_proba(X[:, :m.n_features_in_])[:, 1] > .5) == (s == "diffusiondb")).mean())
        print(s, found[s], flush=True)
    json.dump(found, open(sys.argv[1], "w"))
