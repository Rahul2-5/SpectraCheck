"""Which validation images does the new model get wrong? For the report only; nothing is tuned from this."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]
import joblib, numpy as np, pandas as pd
from aidetect.io_utils import load_config
from aidetect.train import make_frequency_matrix
D = Path("/content/drive/MyDrive/aidetect"); cfg = load_config(P / "config_r2_blocks.yaml")
f = pd.concat(map(pd.read_parquet, sorted((D / "r2_blocks/features/val").glob("*.parquet"))), ignore_index=True); x, _ = make_frequency_matrix(f, cfg, r0=120, k_mad=5)
p = joblib.load(D / "r2_blocks/phase6_checkpoints/frequency_svm.joblib").predict_proba(x)[:, 1]
m = f[["id", "label"]].assign(p=p).merge(pd.read_csv(D / "r2/data/audit/active_manifest.csv").drop(columns=["label"]), on="id"); print([c for c in m.columns if "source" in c or "jpeg" in c or "quality" in c][:12])
real, ai = m[m.label == 0], m[m.label == 1]; print("real called AI:", int((real.p > .5).sum()), "| AI missed:", int((ai.p <= .5).sum()))
side = real[["source_width", "source_height"]].min(axis=1)
for name, g in real.groupby(pd.cut(side, [0, 330, 400, 520, 10000])): print("real, short side", name, len(g), "called AI:", int((g.p > .5).sum()))
q = next((c for c in m.columns if "quality" in c), None)
if q: print(real.assign(wrong=real.p > .5).groupby(pd.cut(real[q], [0, 80, 90, 95, 97, 100])).wrong.agg(["size", "sum"]))
sure = np.maximum(p, 1 - p); ok = (p > .5) == (m.label.to_numpy() == 1)
for lo, hi in ((.5, .8), (.8, .95), (.95, 1.01)): k = (sure >= lo) & (sure < hi); print(f"confidence {lo}-{min(hi, 1)}: {k.sum()} images, {100 * ok[k].mean():.1f}% right")
