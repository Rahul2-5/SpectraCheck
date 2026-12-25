"""usage: twice_cv2.py <design> ...   3-fold CV on TRAINING images (grouped by image) and the FIRST outside sample, for different website copies.
now: saved once. half: half of the website copies and patches were saved at another website quality first. all: all of them. extra: once, plus a further copy saved twice."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src")]; S = Path("/tmp/claude-0/s/794284144744/scratchpad"); D = Path("/content/drive/MyDrive/aidetect")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from aidetect.io_utils import load_config
from aidetect.train import make_frequency_matrix
cfg = load_config(P / "config_r2_blocks.yaml"); C, gamma = 145.2824663751601, 0.0007068974950624604
def load(n): f = pd.concat(map(pd.read_parquet, sorted((D / "r2_blocks/features" / n).glob("*.parquet"))), ignore_index=True); return f, make_frequency_matrix(f, cfg, r0=120, k_mad=5)[0]
F, X = load("train"); ids, y = F.id.to_numpy(), F.label.to_numpy(); A, B = load("train_photo")[1], load("train_web")[1]; Q, V = load("train_patches")
T = pd.concat([pd.read_pickle(S / n) for n in ("twice.pkl", "twice2.pkl", "twice3.pkl")]); pick = lambda k: T[T.kind == k].set_index("id").v; W2, N, N2, N3, P2 = (np.stack(pick(k).loc[ids]) for k in ("web2", "ninety", "whole2", "crop90", "first")); pt = pick("patch_web2")
owner = Q.id.str.replace(r"_patch\d+$", "", regex=True).to_numpy(); py = Q.label.to_numpy(); again = Q.id.isin(pt.index).to_numpy(); V2 = V.copy(); V2[again] = np.stack(pt.loc[Q.id[again]])
rng = np.random.default_rng([42, 7]); hi = rng.permutation(len(ids)) % 2 == 1; hp = again & (rng.permutation(len(Q)) % 2 == 1)
BH, VH = np.where(hi[:, None], W2, B), np.where(hp[:, None], V2, V)
ROWS = {"now": ([X, A, B], V), "half": ([X, A, BH], VH), "all": ([X, A, W2], V2), "extra": ([X, A, B, W2], VH)}
bg, out = pd.read_pickle(S / "official/big.pkl"), pd.read_pickle(S / "official/outside.pkl"); out = out[out.v.notna()]
HELD = {"as is": (X, ids, y), "photo": (A, ids, y), "web": (B, ids, y), "web twice": (W2, ids, y), "photo,cut,web": (P2, ids, y), "whole twice": (N2, ids, y), "90>80": (N, ids, y), "90,cut,80": (N3, ids, y), "patch": (V[~again], owner[~again], py[~again]), "patch web": (V[again], owner[again], py[again]), "patch twice": (V2[again], owner[again], py[again])}


def fit(design, known):
    parts, patch = ROWS[design]; k = np.isin(owner, known); r = np.isin(ids, known)
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, class_weight="balanced", cache_size=700)).fit(np.vstack([*(Z[r] for Z in parts), patch[k]]), np.concatenate([*(y[r] for _ in parts), py[k]]))


def job(a):
    design, fold = a
    if fold == 3:
        m = fit(design, ids); s = {**{s: m.decision_function(np.stack(bg[bg.source == s].whole)) for s in ("docci", "flickr2k")}, **{s: m.decision_function(np.stack(g.v)) for s, g in out.groupby("source", sort=False)}, "ddb q85": m.decision_function(np.stack(out[out.source == "diffusiondb"].w))}
        return design, fold, {k: 100 * float(np.mean((v > 0) == k.startswith(("diff", "ddb")))) for k, v in s.items()}
    tr, te = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))[fold]; m = fit(design, ids[tr]); res = {}
    for k, (v, o, l) in HELD.items(): w = np.isin(o, ids[te]); res[k] = (m.predict(v[w]) == l[w], l[w])
    return design, fold, res


if __name__ == "__main__":
    t = time.time(); jobs = [(d, k) for d in sys.argv[1:] for k in range(4)]
    with ProcessPoolExecutor(4) as pool: done = list(pool.map(job, jobs))
    for d in sys.argv[1:]:
        cv = {k: [np.concatenate(z) for z in zip(*(r[k] for dd, f, r in done if dd == d and f < 3))] for k in HELD}
        print(f"{d:<6}| " + " ".join(f"{k} {50 * (g[l == 1].mean() + g[l == 0].mean()):.1f}({100 * g[l == 1].mean():.0f}/{100 * g[l == 0].mean():.0f})" for k, (g, l) in cv.items()) + " | OUT " + " ".join(f"{k} {v:.0f}" for k, v in next(r for dd, f, r in done if dd == d and f == 3).items()), flush=True)
    print(round(time.time() - t), "s")
