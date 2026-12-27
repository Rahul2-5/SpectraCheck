"""Where the measured images lie on disk: one index per set, with absolute paths."""
import os, pandas as pd; S = "/tmp/claude-0/s/794284144744/scratchpad/"; where = {}
for r in ("ds/big", "ds/of", "ds/v4/train", "ds/v5/train", "ds/r2src", "ds/data", "ds/final", "ds/v4/final", "ds/v5/final", "ds/v5/choose", "ds/v4", "ds/indep"):
    for d, _, fs in os.walk(S + r):
        for f in fs: where.setdefault(f, os.path.join(d, f))
def path(p):
    p = str(p)
    return p if os.path.isabs(p) and os.path.exists(p) else where.get(os.path.basename(p), "")
for n in ("trial5",):
    d = pd.read_csv(S + f"v4/f/{n}.csv", keep_default_na=False); o = pd.DataFrame({"file": d.file.map(path), "label": d.label, "model": d.model, "row": range(len(d))}); k = o[o.file != ""]; T = S + f"v6/idx/{n}"; os.makedirs(T, exist_ok=True); k.to_csv(T + "/index.csv", index=False); print(n, len(d), "found", len(k), end="; ")
