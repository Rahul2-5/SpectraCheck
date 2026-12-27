"""usage: stream.py JOB [processes] [downloads]   Read pictures from public collections, measure them at once and keep only the numbers.
Parts of 200 pictures are written to v6/f/parts/JOB/, a restart skips finished units."""
import gc, hashlib, io, json, multiprocessing, os, random, sys, tarfile, threading, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [os.environ.get("RECIPE", S + "/v6/scripts"), S + "/v6/py"]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
KIND = {"PNG": "png", "WEBP": "webp", "TIFF": "tif"}; F = Path(S + "/v6/f/parts")
def work(b, name, mode):
    import recipe
    try: r = recipe.MODES[mode](b, name); return None if r is None else r.astype("float32")
    except Exception as e: return repr(e)[:80]
def look(b):
    from PIL import Image; Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(b)) as im: return im.width, im.height, im.format, "A" in im.getbands() or "transparency" in im.info
class Store:
    def __init__(self, job): self.d = F / job; self.d.mkdir(parents=True, exist_ok=True); self.rows, self.x, self.lock, self.n, self.k = [], [], threading.Lock(), 0, len(list(self.d.glob("*.csv"))); self.done = set(); [self.done.update(pd.read_csv(f, keep_default_na=False).unit) for f in self.d.glob("*.csv")]; u = self.d / "units.txt"; self.log = u; self.done |= set(u.read_text().split("\n")) if u.exists() else set()
    def add(self, unit, rows, x):
        with self.lock:
            self.rows += rows; self.x += x; self.n += len(rows)
            with open(self.log, "a") as h: h.write(unit + "\n")
            if len(self.rows) >= 200: self.flush()
    def flush(self):
        if self.rows: np.save(self.d / f"{self.k:04d}.npy", np.stack(self.x)); pd.DataFrame(self.rows).to_csv(self.d / f"{self.k:04d}.csv", index=False); self.k += 1; self.rows, self.x = [], []
def run(job, units, mode, procs, loads, least=272, most=90e6):
    """units: list of (name, function that yields (bytes, facts)); facts need label and model, "file" fixes the name."""
    st = Store(job); units = [u for u in units[: int(os.environ.get("UNITS", 10**6))] if u[0] not in st.done]; print(job, len(units), "units to read,", len(st.done), "done before", flush=True); t0 = time.time(); slots = threading.Semaphore(procs * 3); bad = {}; seen = set(); L = threading.Lock(); c = [0, 0]
    # Fresh processes: copies of a process that already runs threads can wait for each other forever.
    with ProcessPoolExecutor(procs, mp_context=multiprocessing.get_context("spawn")) as pool, ThreadPoolExecutor(loads) as ex:
        def one(u):
            name, get = u; wait, rows, x = [], [], []
            try:
                for b, facts in get():
                    h = hashlib.sha256(b).hexdigest()
                    with L:
                        if h in seen: continue
                        seen.add(h); c[1] += len(b)
                    try: w, q, k, alpha = look(b)
                    except Exception as e: bad["unreadable"] = bad.get("unreadable", 0) + 1; continue
                    if min(w, q) < least or w * q > most: bad["size"] = bad.get("size", 0) + 1; continue
                    f = facts.pop("file", None) or f"{h[:20]}.{KIND.get(k, 'jpg')}"; slots.acquire(); j = pool.submit(work, b, f, mode); j.add_done_callback(lambda _: slots.release()); wait.append((dict(file=f, **facts, unit=name, sha256=h, width=w, height=q, kind=k, alpha=alpha, bytes=len(b)), j)); b = None
            except Exception as e: print("problem", name[-70:], repr(e)[:110], flush=True); bad["unit"] = bad.get("unit", 0) + 1; return
            for r, j in wait:
                y = j.result()
                if isinstance(y, np.ndarray): rows.append(r); x.append(y)
                else: bad[str(y)] = bad.get(str(y), 0) + 1
            st.add(name, rows, x); gc.collect()
            with L:
                c[0] += 1
                if c[0] % 10 == 0 or c[0] == len(units): print(c[0], "units", st.n, "pictures", round(c[1] / 1e9, 1), "GB", round(time.time() - t0), "s", bad or "", flush=True)
        list(ex.map(one, units))
    st.flush(); print("finished", job, st.n, "pictures", round(time.time() - t0), "s", bad, flush=True)
def group_reader(repo, rev, path, group, column, picks):
    """picks: {row in the group: facts}"""
    def get():
        from grab import WebFile, pq, url; f = WebFile(url(repo, rev, path), 2**20); q = pq.ParquetFile(f); size = q.metadata.row_group(group).total_byte_size
        if size > 5e8:
            at = 0
            for bb in q.iter_batches(batch_size=25, row_groups=[group], columns=[column]):
                for i in range(len(bb)):
                    if at + i in picks: v = bb.column(0)[i].as_py(); yield (v["bytes"] if isinstance(v, dict) else v), dict(picks[at + i])
                at += len(bb)
                if at > max(picks): break
        else:
            c = q.read_row_group(group, columns=[column])[column]
            for i, facts in picks.items(): v = c[i].as_py(); yield (v["bytes"] if isinstance(v, dict) else v), dict(facts)
    return get
def listed(repo): from grab import listing; return listing(repo)
def job_older():
    """The older training images that are no longer on disk: only the added versions."""
    d = pd.read_csv(S + "/v4/f/all5.csv", keep_default_na=False); k = pd.read_csv(S + "/v6/idx/all5/index.csv"); m = d[~d.index.isin(set(k.row))]; R = "ComplexDataLab/OpenFake"
    # Few downloads: only the parts with most large photos, which website copies shrink a lot.
    done = set((F / "older/units.txt").read_text().split("\n")); size = m[["width", "height"]].apply(pd.to_numeric, errors="coerce").max(axis=1); n = ((size > 1300) & (m.label == "real")).groupby(m.part).sum(); n = n[~n.index.isin(done)].sort_values(ascending=False); m = m[m.part.isin(set(n.index[:50]) | done)]; v = listed(R)["rev"]; out = []
    for p, g in m.groupby("part"):
        path, group = p.rsplit("#", 1); want = {f.split(".")[0]: (f, l, mo) for f, l, mo in zip(g.file, g.label, g.model)}
        def get(path=path, group=int(group), want=want, p=p):
            from grab import WebFile, pq, url; c = pq.ParquetFile(WebFile(url(R, v, path), 2**20)).read_row_group(group, columns=["image"])["image"]
            for i in range(len(c)):
                b = c[i].as_py(); b = b["bytes"] if isinstance(b, dict) else b; h = hashlib.sha256(b).hexdigest()[:20]
                if h in want: yield b, dict(file=want[h][0], label=want[h][1], model=want[h][2], part=p)
        out.append((p, get))
    return out, "added", 200
def job_cfe():
    """Commercial AI tools, LAION pictures and camera originals without any compression (CommunityForensics-Eval)."""
    R = "OwensLab/CommunityForensics-Eval"; v = listed(R)["rev"]; t = pd.read_pickle(S + "/v6/cf_eval.pkl"); t = t[~t.nsfw_flag.astype(str).str.lower().isin(["true", "1", "nsfw"])]; s = t.resolution.str.extract(r"(\d+)x(\d+)").astype(float); t = t[(s.min(axis=1) >= 272).to_numpy()]; r = 11
    W = {"Firefly_Image2": 170, "Firefly_Image3": 170, "MidjourneyV5_2": 120, "MidjourneyV6_1": 120, "Imagen3": 110, "Dalle3": 110, "Dalle2": 80, "IdeogramV1": 80, "IdeogramV2": 90, "stable_cascade": 70, "kandinsky_2_2": 70, "LCM_lora_sdxl": 60, "LCM_lora_ssd1b": 60, "FLUX-dev": 60, "FLUX-schnell": 60, "DeciDiffusionV2": 50, "kvikontent_midjourney_v6": 50, "Hourglass": 40, "LCM_lora_sdv15": 40}
    a = t[t.label == 1]; b = t[t.label == 0]; P = [g.sample(min(len(g), W.get(m, 0)), random_state=r) for m, g in a.groupby("model_name")]; P += [b[b.real_source == "LAION"].groupby(["part", "group"]).sample(frac=1, random_state=r).groupby(["part", "group"]).head(3).sample(420, random_state=r), b[b.real_source == "RAISE"].groupby(["part", "group"]).head(2).sample(300, random_state=r)]; P = pd.concat(P); print(len(P), P.groupby(["part", "group"]).ngroups, "groups", P.label.value_counts().to_dict(), flush=True); out = []
    for (p, g), z in P.groupby(["part", "group"]): out.append((f"{p}#{g}", group_reader(R, v, p, int(g), "image_data", {int(x.row): dict(label="fake" if x.label else "real", model=(x.model_name if x.label else {"RAISE": "camera originals (RAISE)"}.get(x.real_source, x.real_source)), part=f"{R}@{v}/{p}#{g}/{x.row}") for x in z.itertuples()})))
    return out, "train", 272
def job_cc():
    """Large Flickr photos with a free licence (CommonCatalog), other parts than before."""
    R = "common-canvas/commoncatalog-cc-by"; d = listed(R); fs = sorted(f[0] for f in d["files"] if f[0].endswith(".parquet")); r = random.Random(4); used = set(r.sample(fs, 14)); rest = [f for f in fs if f not in used]; r = random.Random(41); out = []
    for f in r.sample(rest, 34)[:24]:
        def get(f=f, x=r.random()):
            from grab import WebFile, pq, url; q = pq.ParquetFile(WebFile(url(R, d["rev"], f), 2**21)); g = int(x * q.num_row_groups); ns = q.schema_arrow.names; col = next(c for c in ns if c in ("jpg", "image", "bytes")); n = {}; k = 0
            for bb in q.iter_batches(batch_size=16, row_groups=[g], columns=["uid", col]):
                for y in bb.to_pylist():
                    b = y[col]["bytes"] if isinstance(y[col], dict) else y[col]
                    if not b or b[:2] != b"\xff\xd8" or n.get(y["uid"], 0) > 1: continue
                    n[y["uid"]] = n.get(y["uid"], 0) + 1; k += 1; yield b, dict(label="real", model="flickr", part=f"{R}@{d['rev']}/{f}#{g}")
                if k >= 48: return
        out.append((f, get))
    return out, "train", 272
class Flow(io.RawIOBase):
    """An archive read while it is being downloaded."""
    def __init__(self, it): self.it, self.buf = it, bytearray()
    def readable(self): return True
    def read(self, n=-1):
        while len(self.buf) < n:
            c = next(self.it, None)
            if c is None: break
            self.buf += c
        o = bytes(self.buf[:n]); del self.buf[:n]; return o
def job_gs():
    """Large AI pictures (2K to 4K) of Seedream 4.5, Google's and Black Forest Labs' tools."""
    R = "gasstation/gs-images-v4"; d = listed(R); t = pd.read_csv(S + "/v6/gs4.csv", keep_default_na=False); size = t.resolution.astype(str).str.extract(r"(\d+)\D+(\d+)").astype(float); t = t[(size.max(axis=1) >= 1900) & (size.min(axis=1) >= 900)].copy()
    t["name"] = np.select([t.model_name.str.contains("seedream-4"), t.model_name.str.contains("seedream-5"), t.c2pa_issuer.str.startswith("Google"), t.c2pa_issuer.str.startswith("Black Forest")], ["seedream-v4.5 large", "seedream-v5.0 large", "Google image tool large", "FLUX.2 large"], ""); t = t[t.name != ""]
    where = {f[0].split("/")[-1]: f[0] for f in d["files"] if f[0].endswith(".tar.gz")}; n = t.groupby("archive_filename").size(); fs = sorted(a for a in n.index[n >= 20] if a in where); out = []
    for f in random.Random(7).sample(fs, min(44, len(fs)))[:14]:
        def get(f=f, want=dict(t[t.archive_filename == f][["file_path_in_archive", "name"]].values)):
            import httpx; from webfile import url; got = {}; most = 8; left = {k: min(most, list(want.values()).count(k)) for k in set(want.values())}
            with httpx.stream("GET", url(R, d["rev"], where[f]), follow_redirects=True, timeout=120) as q:
                q.raise_for_status(); tar = tarfile.open(fileobj=Flow(q.iter_bytes(2**20)), mode="r|gz", bufsize=2**20); seen = 0
                for m in tar:
                    seen += m.size; k = want.get(m.name) or want.get(m.name.lstrip("./"))
                    if k and got.get(k, 0) < most: got[k] = got.get(k, 0) + 1; yield tar.extractfile(m).read(), dict(label="fake", model=k, part=f"{R}@{d['rev']}/{where[f]}#{m.name}")
                    if all(got.get(k, 0) >= v for k, v in left.items()) or seen > 4e8: return
        out.append((f, get))
    return out, "train", 272
def job_spaq():
    """Phone photos (SPAQ): those after the 700 that were used before."""
    return [], "train", 272  # left out: 3 GB for more photos of the same kind
    from webfile import ask, url; import httpx
    R, v, p = "chaofengc/IQA-PyTorch-Datasets", "f97c4f5dbdbdea7039bc9b80db808313347b1bef", "spaq.tgz"; old = set(pd.read_csv(S + "/v4/f/all5.csv", usecols=["file"]).file.str[:20])
    def get():
        n = 0
        with httpx.stream("GET", url(R, v, p), follow_redirects=True, timeout=120) as q:
            tar = tarfile.open(fileobj=Flow(q.iter_bytes(2**20)), mode="r|gz", bufsize=2**20)
            for m in tar:
                if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg")):
                    b = tar.extractfile(m).read()
                    if hashlib.sha256(b).hexdigest()[:20] in old: continue
                    n += 1; yield b, dict(label="real", model="spaq", part=f"{R}@{v}/{p}/{m.name}")
                    if n >= 700: return
    return [("spaq", get)], "train", 272
def job_cfs():
    """Hundreds of small fine-tuned models and older research models (CommunityForensics-Small), landscape photos and COCO photos."""
    return [], "train", 272  # left out: several GB for a few hundred pictures
    R = "OwensLab/CommunityForensics-Small"; d = listed(R); v = d["rev"]; fs = sorted(f[0] for f in d["files"] if f[0].endswith(".parquet")); r = random.Random(12); out = []
    for f in r.sample(fs, 40):
        def get(f=f, start=r.randrange(0, 2000)):
            from grab import WebFile, pq, url; q = pq.ParquetFile(WebFile(url(R, v, f), 2**21)); ns = q.schema_arrow.names; col = "image_data" if "image_data" in ns else "image"; m = q.read_row_group(0, columns=[c for c in ns if c != col]).to_pandas(); m["row"] = range(len(m)); m = m[~m.nsfw_flag.astype(str).str.lower().isin(["true", "1", "nsfw"])] if "nsfw_flag" in m else m; m = m[m.row.between(start, start + 700)] if len(m) > 900 else m
            origin = m.model_name.astype(str) + " " + (m.real_source.astype(str) if "real_source" in m else "")
            m = m[~((m.label == 0) & origin.str.lower().str.contains("imagenet"))]  # the project's sealed test photos come from there
            m = m.assign(name=m.model_name.astype(str)); p = m.sample(frac=1, random_state=5).groupby(["label", "name"]).head(2); p = pd.concat([p[p.label == 1].head(60), p[p.label == 0], m[m.label == 0].sample(min(12, (m.label == 0).sum()), random_state=3)]).drop_duplicates("row"); P = {int(x.row): x for x in p.itertuples()}; at = 0
            if not P: return
            for bb in q.iter_batches(batch_size=25, row_groups=[0], columns=[col]):
                for i in range(len(bb)):
                    if at + i in P: x = P[at + i]; y = bb.column(0)[i].as_py(); yield (y["bytes"] if isinstance(y, dict) else y), dict(label="fake" if x.label == 1 else "real", model=x.name, arch=str(x.architecture), part=f"{R}@{v}/{f}#0/{at + i}")
                at += len(bb)
                if at > max(P): break
        out.append((f, get))
    return out, "train", 272
def job_disk(name, mode):
    """Pictures on disk: an index with file (address on disk), label and model; 40 per unit."""
    d = pd.read_csv(f"{S}/v6/idx/{name}/index.csv", keep_default_na=False).sample(frac=1, random_state=1); out = []
    for i in range(0, len(d), 40):
        def get(z=d.iloc[i : i + 40]):
            for x in z.to_dict("records"): p = x.pop("file"); yield open(p, "rb").read(), dict({k: v for k, v in x.items() if k in ("label", "model", "row", "use", "part", "copy", "subreddit")}, file=os.path.basename(p))
        out.append((f"{name} {i}", get))
    return out, mode, 256
if __name__ == "__main__":
    J = sys.argv[1]; procs, loads = (0, 0) if J == "join" else (int(sys.argv[2]) if len(sys.argv) > 2 else 3, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    if J == "join":
        for j in sys.argv[2:]: fs = sorted((F / j).glob("*.csv")); pd.concat([pd.read_csv(f, keep_default_na=False) for f in fs]).to_csv(S + f"/v6/f/{j}.csv", index=False); x = np.concatenate([np.load(f.with_suffix(".npy")) for f in fs]); np.save(S + f"/v6/f/{j}.npy", x); print(j, x.shape)
    elif J.startswith("disk:"): _, name, mode = J.split(":"); u, mode, least = job_disk(name, mode); run(f"{name}_{mode}", u, mode, procs, 2, least)
    else: u, mode, least = globals()["job_" + J](); run(J, u, mode, procs, loads, least)
