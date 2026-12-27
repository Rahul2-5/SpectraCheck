"""usage: merge7.py [SET ...]   Adds the version "edited" to the training sets: v6/t/SET.npy (six versions) + v6/f/parts/*_edited -> v6/t7/SET.npy (seven, NaN where the picture was gone).
The set with six versions is deleted when the new one is complete and equal in the first six versions."""
import sys, os; import numpy as np, pandas as pd; from pathlib import Path
S = Path("/tmp/claude-0/s/794284144744/scratchpad/v6"); FROM = {"all5": "all5d"}; name = lambda s: s.map(lambda f: Path(f).name); (S / "t7").mkdir(exist_ok=True)
for n in sys.argv[1:] or ("all5", "trial5", "new_a", "new_o", "g_train", "video", "graphics", "reddit", "cfe", "cc", "gs", "coco"):
    d = pd.read_csv(S / f"t/{n}.csv", keep_default_na=False, low_memory=False); x = np.load(S / f"t/{n}.npy", mmap_mode="r"); assert x.shape[1] <= 6 and len(d) == len(x); p = S / "f/parts" / (FROM.get(n, n) + "_edited"); row = pd.Series(range(len(d)), index=name(d.file)); assert not row.index.duplicated().any()
    out = np.lib.format.open_memmap(S / f"t7/{n}.npy", "w+", np.float32, (len(d), 7, *x.shape[2:]))
    for a in range(0, len(d), 2000): b = np.asarray(x[a : a + 2000]); out[a : a + 2000, : x.shape[1]] = b; out[a : a + 2000, x.shape[1] :] = np.nan
    k = m = 0
    for f in sorted(p.glob("*.csv")) if p.exists() else []:
        e = pd.read_csv(f, keep_default_na=False); v = np.load(f.with_suffix(".npy")); at = row.reindex(name(e.file)).to_numpy(); ok = ~pd.isna(at); out[at[ok].astype(int), 6] = v[ok, 0]; k += int(ok.sum()); m += int((~ok).sum())
    out.flush(); del out; q = np.load(S / f"t7/{n}.npy", mmap_mode="r")
    for a in range(0, len(d), 4000): assert np.array_equal(q[a : a + 4000, : x.shape[1]], x[a : a + 4000], equal_nan=True)
    d.to_csv(S / f"t7/{n}.csv", index=False); print(n, len(d), "pictures; edited", k, "not in the set", m, "| pictures per version", np.isfinite(q[:, :, 0, 0]).sum(0).tolist(), flush=True); del x, q; os.remove(S / f"t/{n}.npy")
