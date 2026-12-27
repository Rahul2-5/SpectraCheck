"""usage: shift.py MODEL ...   Does the answer depend on where the patches lie? 160 AI images and 160 photos for choosing, patches on the blocks and moved by 1 to 15 pixels."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v4/scripts"); import numpy as np, pandas as pd, joblib, train, recipe; from concurrent.futures import ProcessPoolExecutor
HOW = {"asis": None, "jpeg85": ("JPEG", 85, 2), "webp80": ("WEBP", 80, 0)}
def one(a):
    f, k = a; im = recipe.load(f); r = np.random.default_rng(k); m = tuple(int(x) for x in r.integers(1, 16, 2))
    if min(im.size) < 272: return None
    s = recipe.size_factor(im, 1600); return recipe.features([p for h in HOW.values() for mv in ((0, 0), m) for p in recipe.patches(im, s, h, move=mv)]).reshape(6, 5, -1)
if __name__ == "__main__":
    c = S + "/v4/f/shift.npz"; d = pd.read_csv(S + "/v4/idx/dev/index.csv", keep_default_na=False); d = d[d.group != "photos_webp"]; d = pd.concat([g.sample(160, random_state=1) for _, g in d.groupby(d.label.eq("real"))])
    if not os.path.exists(c):
        with ProcessPoolExecutor(2) as ex: r = list(ex.map(one, list(zip(d.file, range(len(d)))), chunksize=4))
        k = np.array([x is not None for x in r]); np.savez(c, X=np.stack([x for x in r if x is not None]), y=(d.label != "real").to_numpy()[k])
    z = np.load(c); X, y = z["X"], z["y"]
    for f in sys.argv[1:]:
        m = joblib.load(f); p = m["vote"].predict_proba(train.scores(m, X).reshape(-1, 2))[:, 1].reshape(X.shape[:2]) > .5; a, r = 100 * p[y].mean(0), 100 * (~p[~y]).mean(0); print(os.path.basename(f), " ".join(f"{h} {a[2*i]:.0f}/{r[2*i]:.0f} moved {a[2*i+1]:.0f}/{r[2*i+1]:.0f} ({(a[2*i+1]+r[2*i+1]-a[2*i]-r[2*i])/2:+.1f})" for i, h in enumerate(HOW)))
