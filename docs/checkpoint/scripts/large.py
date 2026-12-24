"""Does training on more patches from the 90 large training photos stop large photos from being called AI? Train images only, plus the outside photos as a yardstick."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys, time; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]; S = Path("/tmp/claude-0/s/794284144744/scratchpad"); D = Path("/content/drive/MyDrive/aidetect")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from aidetect.io_utils import load_config
from aidetect.train import make_frequency_matrix
cfg = load_config(P / "config_r2_blocks.yaml")
def load(n):
    f = pd.concat(map(pd.read_parquet, sorted((D / "r2_blocks/features" / n).glob("*.parquet"))), ignore_index=True); return f.id.to_numpy(), f.label.to_numpy(), make_frequency_matrix(f, cfg, r0=120, k_mad=5)[0]
ids, y, X = load("train"); _, _, A = load("train_photo"); _, _, B = load("train_web"); pt = pd.read_pickle(S / "official/patches.pkl"); pid = pt.id.to_numpy(); raw, web = np.stack(pt.raw), np.stack(pt.web)
at = pd.read_pickle(S / "official/ai_patches.pkl"); aid = at.id.to_numpy(); araw, aweb = np.stack(at.raw), np.stack(at.web); odd = np.arange(len(pid)) % 2 == 1; aodd = np.arange(len(aid)) % 2 == 1
sc = pd.concat([pd.read_pickle(S / f"official/scaled_{k}.pkl") for k in range(4)]).set_index("id").loc[ids]; sweb = np.stack(sc.web); up = np.stack(sc.up); has = sc.down.notna().to_numpy(); down = np.zeros_like(up); down[has] = np.stack(sc.down[has])
big = pd.read_pickle(S / "official/big.pkl"); out = pd.read_pickle(S / "official/outside.pkl"); out = out[out.v.notna()]
YARD = {"docci": (np.stack(big[big.source == "docci"].whole), 0), "docci 640": (np.stack(big[big.source == "docci"]["at 640"]), 0), "flickr2k": (np.stack(big[big.source == "flickr2k"].whole), 0), **{s: (np.stack(g.v), int(s == "diffusiondb")) for s, g in out.groupby("source", sort=False)}, "diffusiondb q85": (np.stack(out[out.source == "diffusiondb"].w), 1)}
svm = lambda: make_pipeline(StandardScaler(), SVC(C=145.2824663751601, gamma=0.0007068974950624604, class_weight="balanced", cache_size=600))
def fit(rows, extra):
    m = svm(); known = ids[rows]; parts = [(X[rows], y[rows]), (A[rows], y[rows]), (B[rows], y[rows])]
    if "resized" in extra: parts.append((sweb[rows], y[rows]))
    for values, owners, label in [e for e in extra if e != "resized"]: k = np.isin(owners, known); parts.append((values[k], np.full(k.sum(), label)))
    return m.fit(np.vstack([v for v, _ in parts]), np.concatenate([l for _, l in parts]))
R = lambda v, k=slice(None): (v[k], pid[k], 0)
G = lambda v, k=slice(None): (v[k], aid[k], 1)
CASES = {"now": [], "web, real only": [R(web)], "web, both classes": [R(web), G(aweb)], "raw+web, both classes": [R(raw), R(web), G(araw), G(aweb)], "half raw half web, both": [R(raw, odd), R(web, ~odd), G(araw, aodd), G(aweb, ~aodd)], "web, both, half as many": [R(web, odd), G(aweb, aodd)], "resized": ["resized"], "resized + half/half": ["resized", R(raw, odd), R(web, ~odd), G(araw, aodd), G(aweb, ~aodd)], "resized + web": ["resized", R(web), G(aweb)]}
name = list(CASES)[int(sys.argv[1])]; extra = CASES[name]; t = time.time()
if sys.argv[2] == "yard":
    from sklearn.metrics import roc_auc_score
    full = fit(np.arange(len(y)), extra); score = {k: full.decision_function(Z) for k, (Z, _) in YARD.items()}
    auc = lambda real, ai: 100 * roc_auc_score(np.r_[np.zeros(len(score[real])), np.ones(len(score[ai]))], np.r_[score[real], score[ai]])
    print(f"{name:<24} " + " | ".join(f"{k} {100*np.mean((score[k] > 0) == l):.1f}" for k, (Z, l) in YARD.items()) + " || separation from AI as is / AI q85: " + " | ".join(f"{r} {auc(r, 'diffusiondb'):.1f}/{auc(r, 'diffusiondb q85'):.1f}" for r in ("docci", "flickr2k", "coco", "food101", "pets")) + f" | {time.time()-t:.0f}s", flush=True)
else:
    kinds = {"as is": X, "photo": A, "web": B, "25% smaller": down, "50% larger": up}; ok = {k: np.zeros(len(y), bool) for k in kinds}
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=42).split(X, y):
        m = fit(tr, extra)
        for k, Z in kinds.items(): ok[k][te] = m.predict(Z[te]) == y[te]
    show = lambda g, w: f"{100*(g[w & (y==1)].mean() + g[w & (y==0)].mean())/2:.1f} ({100*g[w & (y==1)].mean():.0f}/{100*g[w & (y==0)].mean():.0f})"
    print(f"{name:<24} CV " + " | ".join(f"{k} {show(g, has if k == '25% smaller' else np.ones(len(y), bool))}" for k, g in ok.items()) + f" | {time.time()-t:.0f}s", flush=True)
