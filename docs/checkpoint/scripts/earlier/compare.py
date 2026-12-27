"""usage: compare.py MODEL.joblib ...    Images for choosing only: AI found / photos kept per version and per group; then the older validation images."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "2")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v4/scripts"); import numpy as np, pandas as pd, joblib, train; from pathlib import Path
D, d = np.load(S + "/v4/f/dev.npy"), pd.read_csv(S + "/v4/f/dev.csv", keep_default_na=False); names = ["asis", "jpeg90", "jpeg80", "webp80", "chat", "small", "cropped", "shot", "web", "phone"]; y = d.y.to_numpy() == 1; own = (d.group != "photos_webp").to_numpy()
V, v = np.load(S + "/gen/v3/choose.npy"), pd.read_csv(S + "/gen/v3/choose.csv", keep_default_na=False); vy = v.y.to_numpy() == 1
P = lambda m, X: m["vote"].predict_proba(train.scores(m, X).reshape(-1, 2))[:, 1].reshape(X.shape[:2])
for f in sys.argv[1:]:
    m = joblib.load(f); p = P(m, D); r = p > .5; a, k = r[y].mean(0) * 100, (~r[~y & own]).mean(0) * 100
    print("==", Path(f).stem, "| all versions", round((a.mean() + k.mean()) / 2, 1)); print("  AI/photo ", " ".join(f"{n} {i:.0f}/{j:.0f}" for n, i, j in zip(names, a, k)))
    print("  as uploaded:", {f"{g} {'AI' if l else 'photo'}": round(100 * ((r[q, 0] == l).mean()), 1) for g in d.group.unique() for l in (True, False) if (q := (d.group == g).to_numpy() & (y == l)).any()})
    print("  phone copy :", {f"{g} {'AI' if l else 'photo'}": round(100 * ((r[q, 9] == l).mean()), 1) for g in d.group.unique() for l in (True, False) if (q := (d.group == g).to_numpy() & (y == l)).any()})
    s = lambda z, l: f"unsure {100 * ((z >= .2) & (z <= .8)).mean():.0f}%, clearly wrong {100 * ((z < .2) if l else (z > .8)).mean():.1f}%, clearly right {100 * ((z > .8) if l else (z < .2)).mean():.0f}%"
    print("  as uploaded AI:", s(p[y, 0], 1), "| photos:", s(p[~y & own, 0], 0), "\n  phone copy  AI:", s(p[y, 9], 1), "| photos:", s(p[~y & own, 9], 0))
    q = P(m, V) > .5
    for g in v.split.unique(): t = (v.split == g).to_numpy(); a, k = q[t & vy].mean(0) * 100, (~q[t & ~vy]).mean(0) * 100; print("  older", g, " ".join(f"{n} {i:.0f}/{j:.0f}" for n, i, j in zip(names, a, k)), "| balanced", round((a.mean() + k.mean()) / 2, 1), flush=True)
