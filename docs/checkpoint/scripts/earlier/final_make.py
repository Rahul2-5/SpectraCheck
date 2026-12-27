"""usage: final_make.py hash | make   The new sample for the last check: no file and no near copy of an image used before, spread over prompts. No scores, no measurements."""
import sys, os, zlib; from pathlib import Path; import numpy as np, pandas as pd; from PIL import Image, ImageOps; from concurrent.futures import ProcessPoolExecutor; from scipy.fft import dctn
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); F = S / "ds/v4/final"; Image.MAX_IMAGE_PIXELS = None
def ph(f):
    try:
        with Image.open(f) as i: w, h = i.size; i.draft("RGB", (256, 256)); a = np.asarray(ImageOps.exif_transpose(i).convert("L").resize((32, 32), Image.LANCZOS), float)
        c = dctn(a, norm="ortho")[:8, :8].ravel(); return "".join("1" if x else "0" for x in c > np.median(c[1:])), w, h
    except Exception as e: return "", 0, 0
def rd(p, g):
    d = pd.read_csv(p / "index.csv", keep_default_na=False).assign(group=g); d["file"] = [str(p / x) for x in d.file]; d["prompt"] = d.prompt if "prompt" in d else ""; return d[["file", "label", "model", "group", "prompt"]]
if sys.argv[1] == "hash":
    new = pd.concat([rd(F / g, g) for g in ("rapidata", "of_test", "of_reddit", "other", "photos", "vizwiz", "flickr30k", "unsplash")] + [rd(S / "ds/v4/more/rapidata", "rapidata")]).assign(use="final")
    old = pd.concat([pd.read_csv(f"{S}/v4/idx/{n}/index.csv", keep_default_na=False)[["file", "label", "model", "group", "prompt"]].assign(use="used") for n in ("new", "old", "dev")] + [rd(p.parent, "earlier").assign(use="used") for d in ("indep", "final") for p in sorted((S / "ds" / d).glob("*/index.csv"))])
    d = pd.concat([new, old]).drop_duplicates("file")
    with ProcessPoolExecutor(2) as ex: r = list(ex.map(ph, d.file, chunksize=32))
    d["phash"], d["width"], d["height"] = zip(*r); d.to_csv(S / "v4/hashes.csv", index=False); print(len(d), d.use.value_counts().to_dict(), "unreadable", (d.phash == "").sum())
if sys.argv[1] == "make":
    drop = set(sys.argv[2:]); d = pd.read_csv(S / "v4/hashes.csv", dtype={"phash": str}, keep_default_na=False); d["stem"] = [Path(f).stem for f in d.file]; n, u = d[d.use == "final"].reset_index(drop=True), d[(d.use == "used") & (d.phash != "")]
    known = set(u.stem) | {Path(x).stem for x in pd.read_csv(S / "gen/all.csv", usecols=["file"]).file}
    bits = lambda p: np.array([[int(c) for c in x] for x in p], np.int16); n["why"] = ""
    def mark(m, w): n["why"] = np.where(np.asarray(m) & (n.why == ""), w, n.why); 
    mark(n[["width", "height"]].min(axis=1).astype(int) < 272, "too small"); mark(n.stem.isin(known), "used before"); mark(n.duplicated("stem"), "repeated"); mark(n.model == "tiny-random-sana", "test model"); mark(n.stem.isin(drop), "screenshot or black")
    ok = (n.phash != "").to_numpy(); B = bits(u.phash); N = bits(n.phash[ok]); near = np.concatenate([(x @ (1 - B.T) + (1 - x) @ B.T).min(1) for x in np.array_split(N, 20)]); q = np.full(len(n), 99); q[ok] = near; mark(q <= 4, "near copy of a used image")
    old = pd.read_csv(S / "gen/all.csv", keep_default_na=False); print(n.groupby("group").why.value_counts().to_string()); k = n[n.why == ""].copy(); r = np.random.default_rng(404); k["r"] = r.random(len(k)); k = k.sort_values("r")
    out = []
    for (g, l), x in k.groupby(["group", k.label.eq("real")]):
        out.append(x.groupby("prompt").head(18) if g == "rapidata" else x.head({"of_test": 250, "of_reddit": 200}.get(g, 999)))
    k = pd.concat(out); (S / "v4/idx/final").mkdir(exist_ok=True); k["kind"] = [Path(f).suffix[1:] for f in k.file]; k[["file", "label", "model", "group", "prompt", "kind", "width", "height"]].to_csv(S / "v4/idx/final/index.csv", index=False)
    print(k.groupby(["group", k.label.eq("real")]).size().to_string(), "\nAI", (k.label != "real").sum(), "real", (k.label == "real").sum(), "prompts", k[k.group == "rapidata"].prompt.nunique(), "Rapidata tools", k[k.group == "rapidata"].model.nunique())
