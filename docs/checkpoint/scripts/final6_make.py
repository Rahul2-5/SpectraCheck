"""The sample for the new final check: no file and no near copy of any picture used before, no black or tiny ones. No scores, no measurements."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, glob; from pathlib import Path; import numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); src = (S / "v4/final_make.py").read_text(); exec(src[:src.index('if sys.argv[1] == "hash"')]); sys.path.insert(0, str(S / "v4"))
def look(f):
    h, w, q = ph(f)
    try:
        with Image.open(f) as i: i.draft("RGB", (256, 256)); g = np.asarray(i.convert("L").resize((128, 128), Image.BILINEAR, reducing_gap=1.0), float)
        return h, w, q, round(g.mean(), 1), round(g.std(), 1)
    except Exception: return h, w, q, 0, 0
if __name__ == "__main__":
    n = pd.concat([rd(p.parent, p.parent.name) for p in sorted((S / "ds/v6/final").glob("*/index.csv"))]).drop_duplicates("file").reset_index(drop=True); n["group"] = n.group.replace({"turpat": "made", "krea": "rapidata_krea"})
    c = S / "v6/idx/final6/look.csv"
    k = pd.read_csv(c, dtype={"phash": str}, keep_default_na=False) if c.exists() else pd.DataFrame(columns=["phash", "width", "height", "mean", "std", "file"]); left = n[~n.file.isin(k.file)]
    if len(left):
        with ProcessPoolExecutor(1) as ex: r = list(ex.map(look, left.file, chunksize=16))
        k = pd.concat([k, pd.DataFrame(r, columns=["phash", "width", "height", "mean", "std"]).assign(file=left.file.to_numpy())]); k.to_csv(c, index=False)
    n = n.merge(k, on="file"); n["stem"] = [Path(f).stem for f in n.file]
    u = [pd.read_csv(S / "v4/hashes.csv", dtype={"phash": str}, keep_default_na=False)[["file", "phash"]]] + [pd.read_csv(f, dtype={"phash": str}, keep_default_na=False)[["file", "phash"]] for f in glob.glob(str(S / "v6/idx/*/look.csv")) if "final6" not in f]
    g = pd.read_csv(S / "gen/all.csv", dtype={"phash": str}, keep_default_na=False)[["file", "phash"]]; u = pd.concat([*u, g]); have = u[u.phash.str.len() == 64]; extra = S / "v6/idx/final6/used5.csv"
    f5 = pd.concat([pd.read_csv(S / f"v4/idx/{x}/index.csv", keep_default_na=False)[["file"]] for x in ("final5", "g_train", "g_choose")]); f5 = f5[~f5.file.isin(have.file)]; f5 = f5[[Path(x).exists() for x in f5.file]]
    if extra.exists(): e = pd.read_csv(extra, dtype={"phash": str}, keep_default_na=False)
    else:
        with ProcessPoolExecutor(1) as ex: e = f5.assign(phash=[x[0] for x in ex.map(ph, f5.file, chunksize=16)]); e.to_csv(extra, index=False)
    have = pd.concat([have, e[e.phash != ""]]).drop_duplicates("phash"); known = {Path(x).stem for x in u.file} | {Path(x).stem for x in f5.file}
    for q in glob.glob("/home/user/SpectraCheck/docs/newer_tools_study/*.csv.gz"): known |= {Path(x).stem for x in pd.read_csv(q, usecols=["file"]).file}
    for q in glob.glob(str(S / "v6/f/parts/*/*.csv")): known |= {Path(x).stem for x in pd.read_csv(q, usecols=["file"]).file}
    bits = lambda p: np.array([[int(c) for c in x] for x in p], np.int16); n["why"] = ""
    def mark(m, w): n["why"] = np.where(np.asarray(m) & (n.why == ""), w, n.why)
    mark(n[["width", "height"]].min(axis=1).astype(int) < 272, "too small"); mark(n.stem.isin(known), "used before"); mark(n["std"].astype(float) < 8, "black or flat"); mark(n.phash == "", "unreadable")
    B, N = bits(have.phash), bits(n.phash); near = np.concatenate([(x @ (1 - B.T) + (1 - x) @ B.T).min(1) for x in np.array_split(N, 40)]); n["near"] = near; made = n.group == "made"; mark((near <= 4) & ~made, "near copy of a used picture")
    D = N @ (1 - N.T) + (1 - N) @ N.T; first = np.array([(D[i, :i] <= 4)[(n.why[:i] == "").to_numpy() & (~made[:i]).to_numpy()].any() for i in range(len(n))]); mark(first & ~made & (n.group != "rapidata"), "near copy inside the sample")
    print(len(have), "used pictures compared"); print(n.groupby("group").why.value_counts().to_string()); k = n[n.why == ""].copy(); r = np.random.default_rng(606); k["r"] = r.random(len(k)); k = k.sort_values("r"); k = pd.concat([x.groupby("prompt").head(12) if g == "rapidata" else x for g, x in k.groupby("group")])
    k["kind"] = [Path(f).suffix[1:] for f in k.file]; k[["file", "label", "model", "group", "prompt", "kind", "width", "height", "near"]].to_csv(S / "v6/idx/final6/index.csv", index=False)
    print(k.groupby(["group", k.label.eq("real")]).size().to_string()); print("AI", (k.label != "real").sum(), "real", (k.label == "real").sum(), "prompts", k[k.group == "rapidata"].prompt.nunique()); print(k[k.group.isin(["reddit", "new_ai_videos", "youtube", "home_videos"])].groupby(["group", "model"]).size().to_string())
