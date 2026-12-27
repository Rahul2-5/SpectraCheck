"""usage: small.py OUT MODEL ...   Very small copies of the choosing images: both classes shrunk to the same shortest side, then saved as JPEG 85. 150 AI images, 150 photos."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v4/scripts"); import numpy as np, pandas as pd, joblib, train, recipe; from PIL import Image; from concurrent.futures import ProcessPoolExecutor; SIDES = (1024, 768, 512, 384)
def one(f):
    im = recipe.load(f); out = np.full((4, 5, 586), np.nan, np.float32)
    for i, s in enumerate(SIDES):
        if min(im.size) >= s: q = s / min(im.size); x = im.resize((round(im.width * q), round(im.height * q)), Image.LANCZOS); out[i] = recipe.features(recipe.patches(x, 1.0, ("JPEG", 85, 2))).reshape(5, -1)
    return out
if __name__ == "__main__":
    d = pd.read_csv(S + "/v4/idx/dev/index.csv", keep_default_na=False); d = d[~d.group.isin(["photos_webp", "flickr30k"])]; d = pd.concat([g.sample(150, random_state=3) for _, g in d.groupby(d.label.eq("real"))]); y = (d.label != "real").to_numpy()
    with ProcessPoolExecutor(2) as ex: X = np.stack(list(ex.map(one, d.file, chunksize=4)))
    np.savez(sys.argv[1], X=X, y=y)
    for f in sys.argv[2:]:
        m = joblib.load(f); r = []
        for i, s in enumerate(SIDES): k = np.isfinite(X[:, i, 0, 0]); p = m["vote"].predict_proba(train.scores(m, X[k, i:i + 1]).reshape(-1, 2))[:, 1]; r.append(f"{s}px: AI {100*(p[y[k]]>.5).mean():.0f}% of {y[k].sum()}, photos {100*(p[~y[k]]<=.5).mean():.0f}% of {(~y[k]).sum()}")
        print(os.path.basename(f), " | ".join(r))
