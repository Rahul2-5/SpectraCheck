"""usage: stills.py NAME ...   Stills of AI videos against stills of real videos (images for choosing): found, kept, ranking, clearly wrong."""
import sys; S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6", S + "/v4"]; import numpy as np, pandas as pd, ev; from sklearn.metrics import roc_auc_score
T = {n: d.reset_index(drop=True) for n, d, x in ev.sets()}; R = {}
isv = lambda d: d.model.astype(str).str.contains("video|sora|veo|kling|wan 2|runway|pika|hailuo|luma ray|seedance", case=False, regex=True)
if len(sys.argv) == 1: print(pd.concat([d[isv(d)].assign(set=n) for n, d in T.items()]).groupby(["set", "group", "y", "model"]).size().to_string()); sys.exit()
for k in sys.argv[1:]:
    P = np.load(S + f"/v6/scores_{k}.npz"); a = np.concatenate([P[n][np.flatnonzero(isv(d) & (d.y == 1))] for n, d in T.items()]); r = np.concatenate([P[n][np.flatnonzero(isv(d) & (d.y == 0))] for n, d in T.items()]); K = [0, 1, 3, 8, 10]
    auc = lambda j: roc_auc_score(np.r_[np.ones(np.isfinite(a[:, j]).sum()), np.zeros(np.isfinite(r[:, j]).sum())], np.r_[a[:, j][np.isfinite(a[:, j])], r[:, j][np.isfinite(r[:, j])]])
    R[k] = {"AI stills": len(a), "real stills": len(r), "AI found": 100 * (a[:, 0] > .5).mean(), "real kept": 100 * (r[:, 0] <= .5).mean(), "average": 50 * ((a[:, 0] > .5).mean() + (r[:, 0] <= .5).mean()), "ranking as is": 100 * auc(0), "ranking 5 versions": 100 * np.mean([auc(j) for j in K]), "real clearly called AI": 100 * (r[:, 0] > .8).mean(), "AI clearly called real": 100 * (a[:, 0] < .2).mean()}
print(pd.DataFrame(R).round(1).to_string())
