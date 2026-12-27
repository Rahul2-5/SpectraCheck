"""usage: reddit.py [threads]   Pictures from Reddit out of the training supplement of OpenFake: AI and real, stills from videos and single pictures.
At most a few per row group, so that many posts are covered. Original bytes; the address is kept."""
import gc, sys, io, hashlib, random, time, threading, json; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from pathlib import Path; from grab import *; import pandas as pd; from PIL import Image; from concurrent.futures import ThreadPoolExecutor; Image.MAX_IMAGE_PIXELS = None
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); T = S / "ds/v6/reddit"; T.mkdir(parents=True, exist_ok=True); R = "ComplexDataLab/OpenFake"; d = listing(R); r = random.Random(66); L = threading.Lock(); t0 = time.time()
t = pd.read_pickle(S / "v6/of_models.pkl"); t["row"] = t.groupby(["part", "group"]).cumcount(); t = t[t.part.str.startswith("supplement/reddit")].copy(); t["kind"] = t.label + " " + t.type
WANT = {"fake video_frame": (1900, 6), "fake image": (1000, 8), "real image": (1900, 14), "real video_frame": (900, 14)}; pick = []
for k, (n, per) in WANT.items():
    g = t[t.kind == k].sample(frac=1, random_state=7).groupby(["part", "group"]).head(per); z = g.groupby("subreddit").size() ** .7; take = (1.15 * n * z / z.sum()).round().astype(int).clip(lower=12)
    pick += [x.head(take[s]) for s, x in g.groupby("subreddit")]
P = pd.concat(pick); print(P.groupby(["kind", "subreddit"]).size().to_string()); J = [(a, b, g) for (a, b), g in P.groupby(["part", "group"])]; r.shuffle(J); print(len(P), "pictures in", len(J), "row groups", flush=True); got = 0; O = pd.read_csv(T / "index.csv", keep_default_na=False).to_dict("records") if (T / "index.csv").exists() else []; had = {x["part"] for x in O}; J = [j for j in J if f"{j[0]}#{j[1]}" not in had]; print(len(had), "groups were done before", flush=True); import pyarrow; pyarrow.set_memory_pool(pyarrow.system_memory_pool())
def one(j):
    global got; part, group, g = j
    try:
        f = WebFile(url(R, d["rev"], part), 2**20); q = pq.ParquetFile(f); c = q.read_row_group(int(group), columns=["image"])["image"]
        with L: got += f.got
        for x in g.itertuples():
            v = c[x.row].as_py(); b = v["bytes"] if isinstance(v, dict) else v; h = hashlib.sha256(b).hexdigest()
            try:
                with Image.open(io.BytesIO(b)) as im: im.load(); w, y, k = *im.size, im.format
            except Exception: continue
            if min(w, y) < 272 or w * y > 60_000_000 or k not in ("PNG", "JPEG", "WEBP", "MPO"): continue
            n = f"{h[:20]}.{ {'PNG': 'png', 'WEBP': 'webp'}.get(k, 'jpg')}"; (T / n).write_bytes(b); O.append(dict(file=n, label=x.label, model=("Reddit AI " if x.label == "fake" else "Reddit ") + ("video stills" if x.type == "video_frame" else "pictures"), subreddit=x.subreddit, date=str(x.release_date)[:10], part=f"{part}#{group}", sha256=h, width=w, height=y, bytes=len(b)))
    except Exception as e: print(part[-30:], group, repr(e)[:90], flush=True)
    c = v = b = f = q = None; gc.collect()
with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
    for i, _ in enumerate(ex.map(one, J), 1):
        if i % 40 == 0: pd.DataFrame(list(O)).drop_duplicates("file").to_csv(T / "index.csv", index=False); print(i, "groups", len(O), "pictures", round(got / 1e9, 1), "GB read", round(time.time() - t0), "s", flush=True)
x = pd.DataFrame(O).drop_duplicates("file"); x.to_csv(T / "index.csv", index=False); print("done", len(x), x.model.value_counts().to_dict(), round(x.bytes.sum() / 1e9, 1), "GB", round(time.time() - t0), "s")
