"""usage: gcompare.py MODEL ...   Pictures made by people, for choosing only: kept as real, per kind and per file version."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v4/scripts"); import numpy as np, pandas as pd, joblib, train; from pathlib import Path
D, d = np.load(S + "/v4/f/g_dev.npy"), pd.read_csv(S + "/v4/f/g_dev.csv", keep_default_na=False); names = ["asis", "jpeg90", "jpeg80", "webp80", "chat", "small", "cropped", "shot", "web", "phone"]
for f in sys.argv[1:]:
    m = joblib.load(f); p = m["vote"].predict_proba(train.scores(m, D).reshape(-1, 2))[:, 1].reshape(D.shape[:2]); k = 100 * (p <= .5); print("==", f.split("scratchpad/")[-1], "kept", " ".join(f"{n} {x:.0f}" for n, x in zip(names, k.mean(0))), "| clearly called AI", round(100 * (p[:, 0] > .8).mean()), "%"); print("  ", {n.split(" (")[0]: round(k[(d.model == n).to_numpy(), 0].mean()) for n in d.model.unique()})
