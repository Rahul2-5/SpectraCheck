"""usage: votes.py DATA PATCH,PATCH IMAGE,IMAGE   Does the vote gain from more than the mean patch score and the image score? Uses saved scores only."""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "2"); S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6", S + "/v4"]; import numpy as np, pandas as pd, joblib, lab, ev
from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import HistGradientBoostingClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
D = "/dev/shm/lab/" + sys.argv[1]; info = joblib.load(D + "/info.joblib"); y, w = lab.weights(info, "vote", {}); tables = {n: d for n, d, x in ev.sets()}
load = lambda names: [np.load(f"{S}/v6/n/{n}.npz") for n in names.split(",")]; P, I = load(sys.argv[2]), load(sys.argv[3])
def cols(which, kind):
    p = np.mean([z[which] for z in P], 0).reshape(-1, 5); i = np.mean([z[which] for z in I], 0); s = np.sort(p, 1); m = p.mean(1); c = np.clip
    base = [m, i]
    if kind == "spread": base += [p.std(1)]
    if kind == "sorted": base = [*s.T, i]
    if kind == "squash": base = [np.tanh(p / 4).mean(1) * 4, i]
    if kind == "more": base = [*s.T, i, p.std(1), abs(i), np.minimum(m, i), np.maximum(m, i)]
    if kind == "minmax": base += [np.minimum(m, i), np.maximum(m, i)]
    if kind == "image only": base = [i]
    if kind == "patch only": base = [m]
    if kind == "mean": base = [(m + i) / 2]
    return np.stack(base, 1)
R = {}
for kind in ("plain", "mean", "patch only", "image only", "spread", "sorted", "squash", "minmax", "more", "trees"):
    k = "more" if kind == "trees" else kind; V = cols("vote", k); model = HistGradientBoostingClassifier(max_depth=3, max_iter=60, learning_rate=.08, min_samples_leaf=200, random_state=0) if kind == "trees" else make_pipeline(StandardScaler(), LogisticRegression(C=1000, max_iter=1000)); model.fit(V, y, **({"sample_weight": w / w.mean()} if kind == "trees" else {"logisticregression__sample_weight": w / w.mean()}))
    Z = {}
    for n, d in tables.items(): q = cols(n, k).reshape(len(d), -1, V.shape[1]); ok = np.isfinite(q).all(-1); o = np.full(ok.shape, np.nan); pr = np.clip(model.predict_proba(q[ok])[:, 1], 1e-9, 1 - 1e-9); o[ok] = np.log(pr / (1 - pr)); Z[n] = o
    R[kind] = lab.ranking(Z, tables)
print(pd.DataFrame(R).T.to_string())
