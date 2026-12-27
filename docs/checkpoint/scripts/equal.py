"""usage: equal.py [keep=94.5] MODEL ...   The same scoreboard, but every model is first moved to the same share of ordinary photos kept (as is), so that only the quality of the ranking counts."""
import sys; S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6", S + "/v4"]; import numpy as np, pandas as pd, ev, weak; from pathlib import Path
from sklearn.metrics import roc_auc_score
keep = 94.5; names = []
for a in sys.argv[1:]:
    if a.startswith("keep="): keep = float(a[5:])
    else: names.append(a)
D = {n: d for n, d, x in ev.sets()}; T = {}; E = {}
photo = lambda d: ((d.y == 0) & ~d.group.isin(["graphics"])).to_numpy(); logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
for f in names:
    k = Path(f).stem; P = dict(np.load(S + f"/v6/scores_{k}.npz")); z = {n: logit(P[n]) for n in P}; main = ("dev", "final", "final5")
    a = np.concatenate([z[n][photo(D[n]), 0] for n in main]); t = np.quantile(a[np.isfinite(a)], keep / 100); Q = {n: 1 / (1 + np.exp(-(z[n] - t))) for n in z}; T[k], e = weak.board(Q, D)
    y = np.concatenate([D[n].y[(D[n].y == 1) | photo(D[n])] for n in main]); K = [0, 1, 3, 8, 10]
    s = np.concatenate([z[n][((D[n].y == 1) | photo(D[n])).to_numpy()] for n in main]); auc = [100 * roc_auc_score(y[np.isfinite(s[:, c])], s[np.isfinite(s[:, c]), c]) for c in range(ev.OLD)]
    E[k] = {"(limit in percent)": round(100 / (1 + np.exp(-t)), 1), "(ranking photos/AI, as is)": round(auc[0], 2), "(ranking photos/AI, 5 versions)": round(np.mean([auc[c] for c in K]), 2), "(ranking photos/AI, all versions)": round(np.mean(auc), 2), **e}
t = pd.DataFrame(T); t.loc["AVERAGE of all lines"] = t.mean().round(1); print(pd.concat([t, pd.DataFrame(E)]).to_string())
