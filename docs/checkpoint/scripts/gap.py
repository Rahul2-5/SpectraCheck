"""usage: gap.py DATA NETWORK ...   Ranking on training rows and on rows of the pictures set aside (weighted as in training)."""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1"); S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6"]; import numpy as np, joblib, lab; from sklearn.metrics import roc_auc_score
D = "/dev/shm/lab/" + sys.argv[1]; info = joblib.load(D + "/info.joblib"); r = np.random.default_rng(0)
for n in sys.argv[2:]:
    m, z = joblib.load(f"{S}/v6/n/{n}.joblib"), np.load(f"{S}/v6/n/{n}.npz"); k = m["kind"]; per = 5 if k == "patch" else 1; y, w = lab.weights(info, "learn", {}); i = np.sort(r.choice(len(y), 25000 if per == 1 else 12000, replace=False)); rows = np.load(D + f"/{k}_learn.npy", mmap_mode="r"); s = lab.odds(m["network"], np.concatenate([rows[per * a : per * a + per] for a in i])).reshape(-1, per).mean(1); v = info["learn"][1][i]
    Y, W = lab.weights(info, "vote", {}); Z = z["vote"].reshape(-1, per).mean(1); V = info["vote"][1]; auc = lambda a, b, c: round(100 * roc_auc_score(a, b, sample_weight=c), 1)
    print(f"{n:8} training {auc(y[i], s, w[i])}  aside {auc(Y, Z, W)} | per version", " ".join(f"{auc(y[i][v == c], s[v == c], w[i][v == c])}/{auc(Y[V == c], Z[V == c], W[V == c])}" for c in range(6)), flush=True)
