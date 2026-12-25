"""usage: several_patches_val.py <model.joblib> <out.json>   The five-patch option of several_patches.py on the 750 validation images. For an open question to the team; it chooses nothing."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys, time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); sys.path.insert(0, str(S / "acc"))
import joblib, numpy as np, pandas as pd
from several_patches import cfg, one
DATA = Path(cfg["paths"]["data_root"])
if __name__ == "__main__":
    t = time.time(); m = joblib.load(sys.argv[1]); s = pd.read_csv(DATA / "splits.csv").merge(pd.read_csv(DATA / "audit/active_manifest.csv")[["id", "rel_path"]], on="id"); s = s[s.split == "val"]; assert len(s) == 750
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 1))) as pool: V = np.stack(list(pool.map(one, [DATA / r for r in s.rel_path], chunksize=8)))
    p = m.predict_proba(V.reshape(-1, V.shape[-1]))[:, 1].reshape(750, 6); y = s.label.to_numpy() == 1; out = {}
    for name, q in (("centre patch", p[:, 0]), ("mean of five", p[:, 1:].mean(1))):
        g = (q > .5) == y; out[name] = {"right": int(g.sum()), "accuracy": float(g.mean()), "ai_found": float(g[y].mean()), "real_kept": float(g[~y].mean()), "brier": float(np.mean((q - y) ** 2))}; print(name, out[name])
    json.dump(out, open(sys.argv[2], "w"), indent=1); print(round(time.time() - t), "s")
