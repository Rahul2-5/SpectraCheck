"""usage: merge.py SET ...    Training tables with all six versions, in v6/t/: features (SET.npy) and one row per picture (SET.csv).
In the table "model" is the group that shares one weight in the training, "tool" the name of the AI tool or photo source."""
import os, sys, glob, hashlib; os.environ["OMP_NUM_THREADS"] = "1"; import numpy as np, pandas as pd; from pathlib import Path
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); T = S / "v6/t"; T.mkdir(exist_ok=True); rd = lambda p: pd.read_csv(p, keep_default_na=False)
def parts(job):
    """All stored parts of a measuring job, each picture once."""
    fs = sorted((S / "v6/f/parts" / job).glob("*.csv")); d = [rd(f).assign(at=i) for i, f in enumerate(fs)]
    for t in d: t["row"] = range(len(t))
    d = pd.concat(d, ignore_index=True) if d else pd.DataFrame(columns=["file", "sha256", "at", "row"]); return d.drop_duplicates("sha256").drop_duplicates("file"), [f.with_suffix(".npy") for f in fs]
def look(name): f = S / f"v6/idx/{name}/look.csv"; k = pd.read_csv(f, dtype={"phash": str}, keep_default_na=False); return dict(zip(k.file.map(lambda p: Path(p).name), k["std"].astype(float)))
def out(name, n): return np.lib.format.open_memmap(T / f"{name}.npy", "w+", np.float32, (n, 6, 5, 586))
def save(name, d, x):
    d = d.assign(y=(d.label != "real").astype(int)); d.to_csv(T / f"{name}.csv", index=False); m = np.isfinite(x[:, :, 0, 0]).mean(0).round(2); print(f"{name:9} {len(d):6} pictures  AI {int(d.y.sum()):6}  real {int((1 - d.y).sum()):6}  groups {d.model.nunique():4}  versions measured", m.tolist(), flush=True); x.flush()
def fresh(name, job, group, keep=lambda d: d):
    d, fs = parts(job); d = keep(d); d["tool"] = d.model; d["model"] = group(d); d = d.sort_values(["at", "row"]).reset_index(drop=True); x = out(name, len(d))
    for i, g in d.groupby("at"): x[g.index.to_numpy()] = np.load(fs[i], mmap_mode="r")[g.row.to_numpy()]
    save(name, d.drop(columns=["at", "row"]), x)
def bright(name):
    """Neither black or flat, nor a near copy of a picture for choosing, nor listed among the older pictures."""
    k = look(name); near = S / f"v6/idx/{name}/near_choosing.csv"; bad = set(pd.read_csv(near).iloc[:, 0]) if near.exists() else set()
    for n in ("all5", "trial5", "new_a", "new_o", "g_train"): bad |= {Path(f).stem[:20] for f in pd.read_csv(S / f"v4/f/{n}.csv", usecols=["file"]).file}
    return lambda d: d[[k.get(f, 99) >= 8 and Path(f).stem[:20] not in bad for f in d.file]].copy()
def old(name):
    d = rd(S / f"v4/f/{name}.csv"); a = np.load(S / f"v4/f/{name}.npy", mmap_mode="r"); x = out(name, len(d)); d["file"] = d.file.map(lambda p: Path(p).name)
    for i in range(0, len(d), 2000): x[i : i + 2000, :5] = a[i : i + 2000]; x[i : i + 2000, 5] = np.nan
    p = S / f"v6/f/{name}_posted.csv"
    if p.exists(): e = rd(p); x[e.row.to_numpy(int), 5] = np.load(p.with_suffix(".npy"))[:, 0]
    e, fs = parts(f"{name}_posted")
    if len(e): at = e.pop("row"); q = pd.concat([rd(f.with_suffix(".csv")) for f in fs]).drop_duplicates("sha256").drop_duplicates("file"); e["old"] = q.row.to_numpy(int); e["row"] = at
    for i, g in e.groupby("at") if len(e) else []: x[g.old.to_numpy(), 5] = np.load(fs[i], mmap_mode="r")[g.row.to_numpy()][:, 0]
    if name == "all5":
        e, fs = parts("older"); where = {f: i for i, f in enumerate(d.file)}; e = e[e.file.isin(where)]
        for i, g in e.groupby("at"):
            k = np.array([where[f] for f in g.file]); v = np.load(fs[i], mmap_mode="r")[g.row.to_numpy()]
            for a_, b_ in ((3, 0), (4, 1), (5, 2)): x[k, a_] = v[:, b_]
    d["tool"] = d.model; save(name, d, x)
tenth = lambda s: s.map(lambda n: int(hashlib.sha256(str(n).encode()).hexdigest(), 16) % 10)
SETS = {
    "graphics": lambda: fresh("graphics", "graphics_train", lambda d: d.model, bright("graphics")),
    "video": lambda: fresh("video", "video_train", lambda d: d.model, bright("video")),
    "reddit": lambda: fresh("reddit", "reddit_train", lambda d: d.model + " " + d.subreddit, bright("reddit")),
    "cfe": lambda: fresh("cfe", "cfe", lambda d: d.model),
    "coco": lambda: fresh("coco", "coco_train", lambda d: d.model, bright("coco")),
    "cfs": lambda: fresh("cfs", "cfs", lambda d: d.model.where(d.label == "real", "small models " + tenth(d.model).astype(str))),
    "cc": lambda: fresh("cc", "cc", lambda d: d.model), "spaq": lambda: fresh("spaq", "spaq", lambda d: d.model), "gs": lambda: fresh("gs", "gs", lambda d: d.model),
    **{n: (lambda n=n: old(n)) for n in ("all5", "trial5", "new_a", "new_o", "g_train")}}
if __name__ == "__main__":
    for n in sys.argv[1:]: SETS[n]()
