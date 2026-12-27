"""usage: unsure.py NAME ...   Clearly right, not sure (20-80%), clearly wrong, for unchanged files of the images for choosing."""
import sys; S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6", S + "/v4"]; import numpy as np, pandas as pd, ev
D = {n: d for n, d, x in ev.sets()}; T = {}
for k in sys.argv[1:]:
    P = np.load(S + f"/v6/scores_{k}.npz"); o = {}
    for name, f in (("AI", lambda n, d: d.y == 1), ("photos", lambda n, d: (d.y == 0) & ~d.group.eq("graphics") & (n in ("dev", "final", "final5"))), ("made by people", lambda n, d: (d.y == 0) & (d.group.eq("graphics") | (n == "choose_check"))), ("video stills", lambda n, d: (d.y == 0) & (n == "vchoose_check"))):
        p = np.concatenate([P[n][np.flatnonzero(np.asarray(f(n, d))), 0] for n, d in D.items()]); p = p if name == "AI" else 1 - p; o[name] = f"{100 * (p > .8).mean():.0f} / {100 * ((p <= .8) & (p >= .2)).mean():.0f} / {100 * (p < .2).mean():.0f}"
    T[k] = o
print("clearly right / not sure / clearly wrong, percent"); print(pd.DataFrame(T).to_string())
