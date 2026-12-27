"""usage: final6.py GROUP ...   Candidates for the new final check, original bytes. Nothing is measured or scored here.
Rows, parts and prompts of all earlier samples and of the training are left out (by hash here, by look in final6_make.py)."""
import sys, io, hashlib, random, time, threading, glob, os; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from pathlib import Path; from grab import *; import pandas as pd; from PIL import Image; from concurrent.futures import ThreadPoolExecutor; Image.MAX_IMAGE_PIXELS = None
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); F = S / "ds/v6/final"; D = Path("/home/user/SpectraCheck/docs/newer_tools_study"); r = random.Random(606)
def known():
    k = set()
    for f in [S / "v4/hashes.csv", S / "gen/all.csv", *map(Path, glob.glob(str(S / "v4/f/*.csv"))), *map(Path, glob.glob(str(D / "*.csv.gz")))]:
        k |= {Path(x).stem for x in pd.read_csv(f, usecols=["file"], keep_default_na=False).file}
    return k
K = known()
def keep(out, seen, group, b, label, model, part, prompt=""):
    h = hashlib.sha256(b).hexdigest()
    if h[:20] in K or h in seen: return False
    seen.add(h)
    try:
        with Image.open(io.BytesIO(b)) as im: im.load(); w, q, k = *im.size, im.format
    except Exception: return False
    if min(w, q) < 272 or w * q > 60_000_000 or k not in ("PNG", "JPEG", "WEBP", "MPO"): return False
    d = F / group; d.mkdir(parents=True, exist_ok=True); n = f"{h[:20]}.{ {'PNG': 'png', 'WEBP': 'webp'}.get(k, 'jpg')}"; (d / n).write_bytes(b); out.append(dict(file=n, label=label, model=model, part=part, prompt=prompt, sha256=h, width=w, height=q, bytes=len(b))); return True
def raw(v): return v["bytes"] if isinstance(v, dict) else v
def save(group, out): x = pd.DataFrame(out).drop_duplicates("file"); x.to_csv(F / group / "index.csv", index=False); print(group, len(x), x.label.value_counts().to_dict(), x.groupby("model").size().sort_values().to_dict() if x.model.nunique() < 40 else f"{x.model.nunique()} names", round(x.bytes.sum() / 1e6), "MB", round(time.time() - t0), "s", flush=True)
def table_rows(group, repo, picks, column):
    """picks: table with part, group, row, label, model"""
    out, seen = [], set(); v = listing(repo)["rev"]
    def one(j):
        (p, g), z = j
        try:
            c = pq.ParquetFile(WebFile(url(repo, v, p), 2**20)).read_row_group(int(g), columns=[column])[column]
            for x in z.itertuples(): keep(out, seen, group, raw(c[int(x.row)].as_py()), x.label, x.model, f"{p}#{g}")
        except Exception as e: print(group, p[-30:], g, repr(e)[:90], flush=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, list(picks.groupby(["part", "group"]))))
    save(group, out)
def fewest_groups(t, want, per=6):
    """Rows for {model: number} out of as few row groups as possible, at most a few of a model per row group."""
    t = t[t.model.isin(want)].sample(frac=1, random_state=606); t = t.groupby(["part", "group", "model"]).head(per); left = dict(want); got = []; gs = {k: z for k, z in t.groupby(["part", "group"])}
    while any(v > 0 for v in left.values()) and gs:
        k = max(gs, key=lambda k: sum(min(left[m], n) / want[m] for m, n in gs[k].model.value_counts().items())); z = gs.pop(k); z = pd.concat([x.head(max(0, left[m])) for m, x in z.groupby("model")])
        if not len(z): break
        got.append(z)
        for m, n in z.model.value_counts().items(): left[m] -= n
    return pd.concat(got)
def of_table(): t = pd.read_pickle(S / "v6/of_models.pkl"); t["row"] = t.groupby(["part", "group"]).cumcount(); return t
def g_openfake():
    t = of_table(); t = t[t.part.str.startswith("core/test") | t.part.str.startswith("core/validation")]; a = t[t.label == "fake"]
    new = {"illustrious": 46, "midjourney-7": 46, "recraft-v2": 34, "recraft-v3": 34, "aurora-20-1-25": 34, "frames-23-1-25": 34, "halfmoon-4-4-25": 34, "lumina-17-2-25": 34}; old = {"gpt-image-1.5": 28, "gpt-image-2": 28, "seedream-v5.0": 28, "ernie-image-turbo": 24, "veo-3": 26, "wan-video-2.5": 26, "sora-2": 26, "ideogram-2.0": 22}
    p = fewest_groups(a, {**new, **old}); print(len(p), "rows in", p.groupby(["part", "group"]).ngroups, "row groups", flush=True)
    b = t[(t.label == "real") & t.model.isin(["laion", "pexels"])] if t[(t.label == "real")].model.isin(["laion", "pexels"]).any() else t.head(0); table_rows("openfake", "ComplexDataLab/OpenFake", p, "image")
def g_reddit():
    t = of_table(); t = t[t.part.str.startswith("reddit/")].sample(frac=1, random_state=606); per = t.groupby(["part", "group"]).size(); p = []
    chosen = random.Random(606).sample(sorted(per.index), 75); t = t[[k in set(chosen) for k in zip(t.part, t.group)]]; t["kind"] = t.label + " " + t.type; W = {"fake video": (190, 4), "fake image": (190, 8), "real image": (160, 12), "real video": (60, 6)}
    for k, (n, m) in W.items(): p.append(t[t.kind == k].groupby(["part", "group"]).head(m).head(n))
    p = pd.concat(p); p["model"] = p.kind.map({"fake video": "Reddit AI video stills", "fake image": "Reddit AI pictures", "real image": "Reddit pictures", "real video": "Reddit video stills"}); print(len(p), "rows in", p.groupby(["part", "group"]).ngroups, "row groups", flush=True); table_rows("reddit", "ComplexDataLab/OpenFake", p, "image")
def g_rapidata():
    R = "Rapidata/text-to-image-human-feedback-benchmark"; d = listing(R); fs = sorted(f[0] for f in d["files"] if f[0].endswith(".parquet")); parts, prompts = set(), set()
    for f in [*glob.glob(str(S / "ds/*/rapidata/index.csv")), *glob.glob(str(S / "ds/v[45]/*/rapidata/index.csv")), str(S / "gen/rapid_prompts2.csv"), str(S / "gen/rapid_prompts.csv")]:
        x = pd.read_csv(f, keep_default_na=False); prompts |= set(x.get("prompt", [])); parts |= {str(q).split("#")[0] for q in x.get("part", [])}
    pick = r.sample([f for f in fs if f not in parts], 118); out, seen = [], set(); print(len(parts), "parts and", len(prompts), "prompts were used before", flush=True)
    def one(f):
        q = random.Random(f)
        try:
            p = pq.ParquetFile(WebFile(url(R, d["rev"], f), 2**22)); g = q.randrange(p.num_row_groups); t = p.read_row_group(g, columns=["image1", "image2", "model1", "model2", "prompt"]).to_pylist(); got = {}
            for x in t:
                for k in "12":
                    if x["prompt"] not in prompts and x["image" + k]: got.setdefault((x["model" + k], x["prompt"]), raw(x["image" + k]))
            ks = sorted(got); q.shuffle(ks); n = 0
            for m, pr in ks:
                if n >= 5: break
                n += keep(out, seen, "rapidata", got[m, pr], "fake", m, f"{f}#{g}", pr)
        except Exception as e: print(f, repr(e)[:90], flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, pick))
    save("rapidata", out)
def g_photos():
    import zipfile; out, seen = [], set()
    for name, repo, n in (("vizwiz", "rmysysv/vizwiz_vqa_images", 120), ("unsplash", "devanshu125/unsplash-lite-small", 120)):
        d = listing(repo); ps = sorted(f[0] for f in d["files"] if f[0].lower().endswith(".jpg")); ps = [p for p in ps if Path(p).stem not in K]; print(name, len(ps), "left", flush=True)
        def get(p):
            try: keep(out, seen, "photos", file_bytes(repo, d["rev"], p), "real", name, f"{repo}@{d['rev']}/{p}")
            except Exception as e: print(name, p[-30:], repr(e)[:60], flush=True)
        with ThreadPoolExecutor(4) as ex: list(ex.map(get, r.sample(ps, n)))
    repo = "nlphuji/flickr30k"; d = listing(repo)
    with zipfile.ZipFile(WebFile(url(repo, d["rev"], "flickr30k-images.zip"), 2**19)) as z:
        ps = sorted(x for x in z.namelist() if x.lower().endswith(".jpg") and "__MACOSX" not in x and not Path(x).name.startswith(".") and Path(x).stem not in K)
        for p in r.sample(ps, 120): keep(out, seen, "photos", z.read(p), "real", "flickr30k", f"{repo}@{d['rev']}/flickr30k-images.zip/{p}")
    save("photos", out)
def pics(v):
    if v is None: return
    if isinstance(v, list):
        for x in v: yield from pics(x)
    elif "cil_pairs" in v: yield from pics(v["cil_pairs"][:1])
    elif "image" in v and "bytes" not in v: yield from pics(v["image"])
    elif v.get("bytes"): yield v["bytes"]
def g_made():
    P = [("logos (amazing_logos)", "iamkaikai/amazing_logos_v4", "data/train", "image", 100, 10), ("logos (TURPAT)", "BILGEM-AI/TURPAT-Logo-3K", "data/", "image", 80, 20), ("book covers (OCR-VQA)", "howard-hou/OCR-VQA", "data/validation", "image", 80, 14), ("figures from research papers (ArxivCap)", "MMInstruction/ArxivCap", "data/", "caption_images", 60, 6), ("website screenshots", "Zexanima/website_screenshots_image_dataset", "data/", "image", 60, 20), ("desktop and phone screens (ScreenSpot)", "rootsautomation/ScreenSpot", "data/test", "image", 40, 20), ("school pictures (ScienceQA)", "lmms-lab/ScienceQA", "ScienceQA-FULL/", "image", 50, 10), ("paintings (WikiArt)", "huggan/wikiart", "data/train", "image", 60, 20)]; out, seen = [], set()
    def one(a):
        name, repo, start, col, n, per = a; q = random.Random(f"606 {repo}"); k = 0; t1 = time.time()
        try:
            d = listing(repo); fs = sorted(f[0] for f in d["files"] if f[0].startswith(start) and f[0].endswith(".parquet")); q.shuffle(fs); used = set()
            for f in fs * 4:
                p = pq.ParquetFile(WebFile(url(repo, d["rev"], f), 2**20)); g = q.randrange(p.num_row_groups)
                if (f, g) in used: continue
                used.add((f, g)); b = []
                for i, bb in enumerate(p.iter_batches(batch_size=20, row_groups=[g], columns=[col])):
                    if i >= 12: break
                    b += [x for v in bb.column(0).to_pylist() for x in pics(v)]
                q.shuffle(b); c = 0
                for x in b:
                    if c >= per or k >= n: break
                    if keep(out, seen, "made", x, "real", name, f"{repo}@{d['rev']}/{f}#{g}"): c += 1; k += 1
                if k >= n or time.time() - t1 > 240: break
        except Exception as e: print(name, repr(e)[:120], flush=True)
        print(name, k, "of", n, round(time.time() - t1), "s", flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, P))
    save("made", out)
def g_turpat():
    R = "BILGEM-AI/TURPAT-Logo-3K"; d = listing(R); out, seen = [], set(); fs = sorted(f[0] for f in d["files"] if f[0].endswith(".parquet"))
    for f in fs:
        p = pq.ParquetFile(WebFile(url(R, d["rev"], f), 2**20))
        for g in r.sample(range(p.num_row_groups), 3):
            c = 0
            for x in p.read_row_group(g, columns=["anchor_img"]).column(0).to_pylist():
                if c < 9: c += keep(out, seen, "turpat", raw(x), "real", "logos (TURPAT)", f"{R}@{d['rev']}/{f}#{g}")
    save("turpat", out)
def g_krea():
    out, seen = [], set()
    for repo, n in (("gershu/krea2-prompt-engineering-t2i", 26), ("stablellama/Krea-2-Raw_samples_Best_of", 20), ("Merserk/Krea-2-Turbo-Checkpoint-Format-Benchmark", 20)):
        d = listing(repo); ns = names(repo); ps = [f[0] for f in d["files"] if f[0].endswith(".parquet")]; print(repo, len(ns), "files", len(ps), "tables", flush=True)
        if ns:
            for p in r.sample(ns, min(n, len(ns))): keep(out, seen, "krea", file_bytes(repo, d["rev"], p), "fake", "Krea 2", f"{repo}@{d['rev']}/{p}")
        else:
            q = pq.ParquetFile(WebFile(url(repo, d["rev"], r.choice(ps)), 2**20)); c = next(x for x in q.schema_arrow.names if "image" in x.lower()); b = [x for x in q.read_row_group(0, columns=[c]).column(c).to_pylist() if x]; r.shuffle(b)
            for x in b[:n]: keep(out, seen, "krea", raw(x), "fake", "Krea 2", f"{repo}@{d['rev']}/{ps[0]}#0")
    save("krea", out)
t0 = time.time()
for g in sys.argv[1:]:
    try: globals()["g_" + g]()
    except Exception as e: print("PROBLEM", g, repr(e)[:200], flush=True)
print("finished")
