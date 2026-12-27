"""usage: ev.py MODEL ...   All images for choosing (never the final sample): AI found / real kept, per set, kind and file version."""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "2")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v6/scripts"); import numpy as np, pandas as pd, joblib, train; from pathlib import Path
N = ["asis", "jpeg90", "jpeg80", "webp80", "chat", "small", "cropped", "shot", "web", "phone", "posted", "enlarged", "blurred"]; OLD = 11  # versions that decide
def edited(n, d, x):
    """Add the two versions that were measured later (NaN where missing)."""
    q = S + f"/v6/f/{n}_edited_check"; z = np.full((len(d), 2, *x.shape[2:]), np.nan, np.float32)
    if Path(q + ".csv").exists():
        e = pd.read_csv(q + ".csv", keep_default_na=False); v = np.load(q + ".npy"); name = lambda s: s.map(lambda f: Path(f).name)
        at = e.row.astype(int).to_numpy() if "row" in e else pd.Series(range(len(d)), index=name(d.file)).reindex(name(e.file)).to_numpy(); ok = ~pd.isna(at); z[at[ok].astype(int)] = v[ok]
    return np.concatenate([x, z], 1)
def sets():
    for n in ("dev", "g_dev", "final", "final5"):
        d = pd.read_csv(S + f"/v4/f/{n}.csv", keep_default_na=False); x = np.load(S + f"/v4/f/{n}.npy", mmap_mode="r"); q = S + f"/v6/f/{n}_posted"
        if Path(q + ".csv").exists():
            e = pd.read_csv(q + ".csv"); z = np.full((len(d), 1, *x.shape[2:]), np.nan, np.float32); z[e.row.to_numpy()] = np.load(q + ".npy"); x = np.concatenate([x, z], 1)
        if "group" not in d: d["group"] = d.model
        yield n, d.assign(y=(d.label != "real").astype(int)), edited(n, d, x)
    for n in ("choose_check", "vchoose_check"):
        if Path(S + f"/v6/f/{n}.csv").exists(): d = pd.read_csv(S + f"/v6/f/{n}.csv", keep_default_na=False); yield n, d.assign(y=(d.label != "real").astype(int), group=d.model), edited(n.removesuffix("_check"), d, np.load(S + f"/v6/f/{n}.npy", mmap_mode="r"))
def prob(m, x):
    o = np.full(x.shape[:2], np.nan)
    for i in range(0, len(x), 500): v = np.asarray(x[i : i + 500]); k = np.isfinite(v[:, :, 0, 0]); s = train.scores(m, np.nan_to_num(v)); o[i : i + 500] = np.where(k, m["vote"].predict_proba(s.reshape(-1, 2))[:, 1].reshape(k.shape), np.nan)
    return o
if __name__ == "__main__":
    out = {}
    for f in sys.argv[1:]:
        m = joblib.load(f); print("=====", f.split("scratchpad/")[-1])
        for n, d, x in sets():
            p = prob(m, x); y = d.y.to_numpy() == 1; out[n] = p; r = np.where(np.isnan(p), np.nan, p > .5); a = 100 * np.nanmean(r[y], 0) if y.any() else np.full(p.shape[1], np.nan); k = 100 * np.nanmean(1 - r[~y], 0) if (~y).any() else np.full(p.shape[1], np.nan); print(f"{n:7} AI/real", " ".join(f"{v} {i:.0f}/{j:.0f}" for v, i, j in zip(N, a, k)), "| mean", round(np.nanmean([np.nanmean(a), np.nanmean(k)]), 1), flush=True)
        np.savez(S + "/v6/scores_" + Path(f).stem + ".npz", **out)
