"""usage: labold.py MODEL.joblib ...   Scores of the two networks of finished models in the format of the test bench (names MODEL_p and MODEL_i)."""
import os, sys; os.environ.setdefault("OMP_NUM_THREADS", "1"); S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6/scripts", S + "/v6", S + "/v4"]; import numpy as np, joblib, train, ev; from pathlib import Path
for f in sys.argv[1:]:
    m, zp, zi = joblib.load(f), {}, {}
    for n, d, x in ev.sets():
        p, i = [], []
        for a in range(0, len(d), 500): v = np.asarray(x[a : a + 500]); ok = np.isfinite(v[:, :, 0, 0]); s = train.scores(m, np.nan_to_num(v)); s[~ok] = np.nan; p.append(s[..., 0]); i.append(s[..., 1])
        zp[n], zi[n] = np.repeat(np.concatenate(p)[..., None], 5, -1).reshape(-1).astype(np.float32), np.concatenate(i).reshape(-1).astype(np.float32)
    for k, z in (("patch", zp), ("image", zi)): o = f"{S}/v6/n/{Path(f).stem}_{k[0]}"; np.savez(o + ".npz", **z); joblib.dump(dict(kind=k), o + ".joblib")
    print("written", Path(f).stem, flush=True)
