"""usage: nearf.py SET_PREFIX TRAIN_PREFIX ...   Near copies without the pictures themselves: the frequency features of the unchanged files are almost equal. Prints the closest pairs. No scores."""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1"); import numpy as np, pandas as pd; from pathlib import Path
def load(p): t = pd.read_csv(p + ".csv", keep_default_na=False); x = np.load(p + ".npy", mmap_mode="r"); out = np.empty((len(t), 1172), np.float32); [out.__setitem__(slice(a, a + 1000), np.concatenate([(v := np.asarray(x[a : a + 1000, 0])).mean(1), v.std(1)], 1)) for a in range(0, len(t), 1000)]; return t, out
q, Q = load(sys.argv[1]); mean, std = np.nanmean(Q, 0), np.nanstd(Q, 0) + 1e-9; z = lambda a: np.clip((a - mean) / std, -8, 8); Q = z(Q); best, who = np.full(len(q), np.inf), np.full(len(q), "", object)
for p in sys.argv[2:]:
    t, X = load(p); ok = np.isfinite(X).all(1); t, X = t[ok].reset_index(drop=True), z(X[ok]); s = (X**2).sum(1)
    for a in range(0, len(q), 256):
        d = (Q[a : a + 256] ** 2).sum(1)[:, None] + s[None] - 2 * Q[a : a + 256] @ X.T; i = d.argmin(1); d = np.sqrt(np.maximum(d[np.arange(len(i)), i], 0) / 1172); b = d < best[a : a + 256]; best[a : a + 256][b] = d[b]; who[a : a + 256][b] = [f"{Path(p).name}: {t.file[k]} ({t.model[k]})" for k in i[b]]
o = pd.DataFrame(dict(file=q.file.map(lambda f: Path(f).name), model=q.model, distance=best.round(3), nearest=who)).sort_values("distance"); print("distance, 1st/5th/50th percentile:", np.percentile(best, [1, 5, 50]).round(3), "below .1:", int((best < .1).sum()), "below .2:", int((best < .2).sum())); print(o.head(int(os.environ.get("TOP", 12))).to_string(index=False)); o.to_csv(f"{sys.argv[1]}.nearest.csv", index=False)
