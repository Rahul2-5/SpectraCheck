"""usage: subset.py <rows variant> <feature subset> [C] [gamma]   Outside yardstick and 3-fold CV on training images for one combination."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys, time; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]; S = Path("/tmp/claude-0/s/794284144744/scratchpad"); D = Path("/content/drive/MyDrive/aidetect")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from aidetect.features import feature_names
from aidetect.io_utils import load_config
from aidetect.train import make_frequency_matrix
cfg = load_config(P / "config_r2_blocks.yaml"); NAMES = feature_names(cfg); t = time.time()
def load(n): f = pd.concat(map(pd.read_parquet, sorted((D / "r2_blocks/features" / n).glob("*.parquet"))), ignore_index=True); return f.id.to_numpy(), f.label.to_numpy(), make_frequency_matrix(f, cfg, r0=120, k_mad=5)[0]
order = np.array([sum(map(int, n.split("_")[-2:])) if n.startswith("block") else -1 for n in NAMES]); spread = np.array(["_spread_" in n for n in NAMES])
SUB = {"all": order >= -1, "blocks": order >= 0, "blocks2": order >= 2, "blocks4": order >= 4, "blocks6": order >= 6, "all4": (order < 0) | (order >= 4), "mean only": (order >= 0) & ~spread}
keep = SUB[sys.argv[2]]; C, gamma = float(sys.argv[3]) if len(sys.argv) > 3 else 145.2824663751601, float(sys.argv[4]) if len(sys.argv) > 4 else 0.0007068974950624604
ids, y, X = load("train"); _, _, A = load("train_photo"); _, _, B = load("train_web"); pt, at = pd.read_pickle(S / "official/patches.pkl"), pd.read_pickle(S / "official/ai_patches.pkl"); pid, aid = pt.id.to_numpy(), at.id.to_numpy(); odd, aodd = np.arange(len(pid)) % 2 == 1, np.arange(len(aid)) % 2 == 1
raw, web, araw, aweb = (np.stack(v) for v in (pt.raw, pt.web, at.raw, at.web))
sc = pd.concat([pd.read_pickle(S / f"official/scaled_{k}.pkl") for k in range(4)]).set_index("id").loc[ids]; sweb, up = np.stack(sc.web), np.stack(sc.up); has = sc.down.notna().to_numpy(); down = np.zeros_like(up); down[has] = np.stack(sc.down[has])
big = pd.read_pickle(S / "official/big.pkl"); out = pd.read_pickle(S / "official/outside.pkl"); out = out[out.v.notna()]
YARD = {"docci": (np.stack(big[big.source == "docci"].whole), 0), "flickr2k": (np.stack(big[big.source == "flickr2k"].whole), 0), **{s: (np.stack(g.v), int(s == "diffusiondb")) for s, g in out.groupby("source", sort=False)}, "ddb q85": (np.stack(out[out.source == "diffusiondb"].w), 1)}
R = lambda v, k=slice(None): (v[k], pid[k], 0)
G = lambda v, k=slice(None): (v[k], aid[k], 1)
H = [R(raw, odd), R(web, ~odd), G(araw, aodd), G(aweb, ~aodd)]
ROWS = {"now": (False, []), "h": (False, H), "r": (True, []), "rh": (True, H), "real web": (False, [R(web)]), "h full": (False, [R(raw), R(web), G(araw), G(aweb)])}
resized, extra = ROWS[sys.argv[1]]


def fit(rows):
    known = ids[rows]; parts = [(Z[rows], y[rows]) for Z in ([X, A, B, sweb] if resized else [X, A, B])]
    for values, owners, label in extra: k = np.isin(owners, known); parts.append((values[k], np.full(k.sum(), label)))
    m = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, class_weight="balanced", cache_size=600)); return m.fit(np.vstack([v for v, _ in parts])[:, keep], np.concatenate([l for _, l in parts]))


full = fit(np.arange(len(y))); score = {k: full.decision_function(Z[:, keep]) for k, (Z, _) in YARD.items()}; auc = lambda r, a: 100 * roc_auc_score(np.r_[np.zeros(len(score[r])), np.ones(len(score[a]))], np.r_[score[r], score[a]])
line = f"{sys.argv[1]:<8} {sys.argv[2]:<9} {keep.sum():>3} | " + " ".join(f"{k} {100*np.mean((score[k] > 0) == l):.0f}" for k, (_, l) in YARD.items()) + " | AUC " + " ".join(f"{r} {auc(r, 'diffusiondb'):.0f}/{auc(r, 'ddb q85'):.0f}" for r in ("docci", "flickr2k", "coco", "food101", "pets"))
kinds = {"as is": X, "photo": A, "web": B, "small": down, "large": up}; ok = {k: np.zeros(len(y), bool) for k in kinds}
for tr, te in StratifiedKFold(3, shuffle=True, random_state=42).split(X, y):
    m = fit(tr)
    for k, Z in kinds.items(): ok[k][te] = m.predict(Z[te][:, keep]) == y[te]
w = {k: has if k == "small" else np.ones(len(y), bool) for k in kinds}
print(line + " | CV " + " ".join(f"{k} {50*(g[w[k] & (y==1)].mean() + g[w[k] & (y==0)].mean()):.1f}({100*g[w[k] & (y==1)].mean():.0f}/{100*g[w[k] & (y==0)].mean():.0f})" for k, g in ok.items()) + f" | {time.time()-t:.0f}s", flush=True)
