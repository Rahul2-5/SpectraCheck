"""usage: paired.py <new model> <old model> <out.json>   Same 750 validation images, both models: which mistakes disappear, which are new?"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import binomtest
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]
from aidetect.io_utils import load_config
from aidetect.train import make_frequency_matrix
S = Path("/tmp/claude-0/s/794284144744/scratchpad")
def rows(root): return pd.concat(map(pd.read_parquet, sorted(Path(root).glob("*.parquet"))), ignore_index=True)
out = {}; sides = {}
for name, cfg, root, model in (("new", "config_r2_blocks.yaml", "/content/drive/MyDrive/aidetect/r2_blocks/features/val", sys.argv[1]), ("old", "config_r2.yaml", "/content/drive/MyDrive/aidetect/r2/features/val", sys.argv[2])):
    f = rows(root); c = load_config(P / cfg); x, _ = make_frequency_matrix(f, c, r0=120, k_mad=5); sides[name] = pd.Series(joblib.load(model).predict(x) == f.label.to_numpy(), index=f.id)
new, old = sides["new"], sides["old"].reindex(sides["new"].index); assert len(new) == 750 and old.notna().all(); old = old.astype(bool)
ci = binomtest(int(new.sum()), len(new)).proportion_ci(method="exact")
out = {"new_right": int(new.sum()), "old_right": int(old.sum()), "fixed": int((new & ~old).sum()), "broken": int((~new & old).sum()), "both_wrong": int((~new & ~old).sum()), "ci_low": ci.low, "ci_high": ci.high}
Path(sys.argv[3]).write_text(json.dumps(out)); print(out)
