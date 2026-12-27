"""The second new sample: Rapidata with new prompts, leftovers of OpenFake that were never scored, new photos, and pictures made by people. No scores, no measurements."""
import sys; from pathlib import Path; import numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); src = (S / "v4/final_make.py").read_text(); exec(src[:src.index('if sys.argv[1] == "hash"')]); F5 = S / "ds/v5/final"
if __name__ == "__main__":
    h = pd.read_csv(S / "v4/hashes.csv", dtype={"phash": str}, keep_default_na=False); used4 = set(pd.read_csv(S / "v4/idx/final/index.csv", keep_default_na=False).file)
    left = h[(h.use == "final") & ~h.file.isin(used4) & h.group.isin(["of_test", "of_reddit"])].copy(); used = h[(h.use == "used") | h.file.isin(used4)]
    new = pd.concat([rd(F5 / g, g) for g in ("rapidata", "vizwiz", "flickr30k", "unsplash", "graphics")]); own = pd.concat([pd.read_csv(S / f"v4/idx/g_{u}/index.csv", keep_default_na=False)[["file", "label", "model", "group", "prompt"]] for u in ("train", "choose")])
    a = pd.concat([new.assign(use="new"), own.assign(use="used")])
    with ProcessPoolExecutor(2) as ex: r = list(ex.map(ph, a.file, chunksize=16))
    a["phash"], a["width"], a["height"] = zip(*r); n = pd.concat([a[a.use == "new"], left.assign(use="new")]).reset_index(drop=True); u = pd.concat([used, a[a.use == "used"]]); u = u[u.phash != ""]; n["stem"] = [Path(f).stem for f in n.file]
    known = {Path(f).stem for f in u.file} | {Path(x).stem for x in pd.read_csv(S / "gen/all.csv", usecols=["file"]).file} | {Path(x).stem for x in pd.read_csv("/home/user/SpectraCheck/docs/newer_tools_study/first_check_images.csv.gz").file}
    bits = lambda p: np.array([[int(c) for c in x] for x in p], np.int16); n["why"] = ""
    def mark(m, w): n["why"] = np.where(np.asarray(m) & (n.why == ""), w, n.why)
    mark(n[["width", "height"]].min(axis=1).astype(int) < 272, "too small"); mark(n.stem.isin(known), "used before"); mark(n.duplicated("stem"), "repeated"); mark(n.model == "tiny-random-sana", "test model")
    ok = (n.phash != "").to_numpy(); B = bits(u.phash); N = bits(n.phash[ok]); near = np.concatenate([(x @ (1 - B.T) + (1 - x) @ B.T).min(1) for x in np.array_split(N, 20)]); q = np.full(len(n), 99); q[ok] = near; mark((q <= 4) & (n.group != "graphics"), "near copy of a used image"); n["near"] = q
    print(n.groupby("group").why.value_counts().to_string()); print("pictures made by people with a similar used picture (flat pictures often look alike):", int(((q <= 4) & (n.group == "graphics")).sum()), n[(q <= 4) & (n.group == "graphics")].model.value_counts().to_dict())
    k = n[n.why == ""].copy(); r = np.random.default_rng(505); k["r"] = r.random(len(k)); k = k.sort_values("r"); k = pd.concat([x.groupby("prompt").head(12) if g == "rapidata" else x for g, x in k.groupby("group")]); k["kind"] = [Path(f).suffix[1:] for f in k.file]
    (S / "v4/idx/final5").mkdir(exist_ok=True); k[["file", "label", "model", "group", "prompt", "kind", "width", "height", "near"]].to_csv(S / "v4/idx/final5/index.csv", index=False); print(k.groupby(["group", k.label.eq("real")]).size().to_string()); print("AI", (k.label != "real").sum(), "real", (k.label == "real").sum(), "prompts", k[k.group == "rapidata"].prompt.nunique(), "tools", k[k.group == "rapidata"].model.nunique())
