"""usage: pics.py GROUP [threads]   Pictures made by people (no photos) and AI-made graphics, original bytes, with their address.
Every collection has one use only: train or choose. Sources of the final check are not here."""
import sys, io, hashlib, random, time, threading; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from pathlib import Path; from grab import *; import pandas as pd; from PIL import Image; from concurrent.futures import ThreadPoolExecutor; Image.MAX_IMAGE_PIXELS = None
D = Path("/tmp/claude-0/s/794284144744/scratchpad/ds/v6"); G = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
#  name, repo, kind, column or start of the path, label, use, number, most per row group
P = [("company logos (organization-logos)", "tzvc/organization-logos", "files", "", "real", "train", 900, 0), ("book covers (Amazon)", "tomaviktor/amazon-book-cover", "rows", "image", "real", "train", 450, 30), ("album covers", "eong/20k-Album-Covers-within-20-Genres", "rows", "image", "real", "train", 250, 25),
 ("film posters", "skvarre/movie_posters-100k", "rows", "image", "real", "train", 250, 20), ("cartoons from television", "Norod78/cartoon-blip-captions", "rows", "image", "real", "train", 250, 250), ("memes", "Lautarosuarez/photo-memes-reddit", "files", "", "real", "train", 300, 0), ("comics in black and white", "MichaelP84/manga-colorization-dataset", "rows", "bw_image", "real", "train", 200, 14),
 ("computer game screens", "Bingsu/Gameplay_Images", "rows", "image", "real", "train", 250, 70), ("old prints", "NationalLibraryOfScotland/nls_chapbook_illustrations", "rows", "image", "real", "train", 80, 10), ("vector drawings (MMSVG)", "OmniSVG/MMSVG-Illustration", "rows", "image", "real", "train", 250, 20),
 ("SDXL Lightning", "takara-ai/arubamu_no_kaba_album_covers", "files", "train/", "fake", "train", 300, 0), ("AI logos (tool not named)", "prikshitG/GeneratedLogos", "files", "", "fake", "train", 250, 0), ("AI cartoons (tool not named)", "anokimchen/Cartoon_illustrations_i2i_1024x1024", "rows", "image", "fake", "train", 200, 14),
 ("GPT Image (style pictures)", "neonforestmist/GPT_Glass_Art_Style_Images", "files", "", "fake", "train", 60, 0), ("GPT Image (style pictures)", "neonforestmist/GPT_Watercolor_Anime_Style_Images", "files", "", "fake", "train", 60, 0), ("GPT Image (style pictures)", "neonforestmist/GPT_Photoreal_3D_Anime_Style_Images", "files", "", "fake", "train", 60, 0),
 ("logos (OSLD)", "VieVie31/OSLD-logo-images", "rows", "image", "real", "choose", 120, 30), ("football club logos", "dezzman/football_clubs_logos", "files", "", "real", "choose", 50, 0), ("rock album covers", "kramp/album-covers-rock-metal-blip", "rows", "image", "real", "choose", 100, 100), ("Persian book covers", "shenasa/bookroom-persian-book-covers-and-titles", "rows", "image", "real", "choose", 100, 40)]
def one(a):
    name, repo, kind, col, label, use, n, per = a; done = D / "lists" / (repo.replace("/", "__") + ".csv"); done.parent.mkdir(parents=True, exist_ok=True)
    if done.exists(): return pd.read_csv(done, keep_default_na=False).to_dict("records")
    r = random.Random(f"6 {repo}"); T = D / use / "graphics"; T.mkdir(parents=True, exist_ok=True); out, seen, t0 = [], set(), time.time()
    def keep(b, part):
        h = hashlib.sha256(b).hexdigest()
        if h in seen: return False
        seen.add(h)
        try:
            with Image.open(io.BytesIO(b)) as im: im.load(); w, q, k = *im.size, im.format
        except Exception: return False
        if min(w, q) < 272 or w * q > 40_000_000 or k not in ("PNG", "JPEG", "WEBP"): return False
        f = f"{h[:20]}.{ {'PNG': 'png', 'JPEG': 'jpg', 'WEBP': 'webp'}[k]}"; (T / f).write_bytes(b); out.append(dict(file=f, label=label, model=name, part=part, sha256=h, width=w, height=q, bytes=len(b))); return True
    try:
        d = listing(repo); v = d["rev"]
        if kind == "files":
            p = [x for x in names(repo) if x.startswith(col)]; r.shuffle(p)
            def get(x):
                if len(out) >= n: return
                try: keep(file_bytes(repo, v, x), f"{repo}@{v}/{x}")
                except Exception as e: print(name, x[-40:], repr(e)[:60], flush=True)
            with ThreadPoolExecutor(6) as ex: list(ex.map(get, p[: int(n * 1.6) + 20]))
        else:
            fs = [f[0] for f in d["files"] if f[0].endswith(".parquet")]; r.shuffle(fs); todo = []
            for f in fs[: max(4, 3 * n // max(1, per))]:
                q = pq.ParquetFile(WebFile(url(repo, v, f), 2**20)); gs = r.sample(range(q.metadata.num_row_groups), min(q.metadata.num_row_groups, max(1, -(-n // (per * min(len(fs), 12))))))
                for g in gs:
                    if q.metadata.row_group(g).total_byte_size > 4e8:
                        z = []
                        for k, bb in enumerate(q.iter_batches(batch_size=20, row_groups=[g], columns=[col])):
                            if k >= 25: break
                            if k % 2 == 0: z += [x[col]["bytes"] for x in bb.slice(0, 6).to_pylist() if x[col]]
                    else: z = [x[col]["bytes"] for x in q.read_row_group(g, columns=[col]).to_pylist() if x[col]]
                    r.shuffle(z); c = 0
                    for b in z:
                        if c >= per or len(out) >= n: break
                        c += keep(b, f"{repo}@{v}/{f}#{g}")
                if len(out) >= n: break
    except Exception as e: print(name, repr(e)[:160], flush=True)
    print(f"{name}: {len(out)} of {n} ({use}, {label})", round(time.time() - t0), "s", flush=True); out = [dict(x, use=use) for x in out[:n]]
    if out: pd.DataFrame(out).to_csv(done, index=False)
    return out
J = [x for x in P if G in ("all", x[5])]
with ThreadPoolExecutor(N) as ex: t = pd.DataFrame([x for o in ex.map(one, J) for x in o]).drop_duplicates("file")
for u, g in t.groupby("use"): g.drop(columns="use").to_csv(D / u / "graphics/index.csv", index=False); print(u, len(g), g.label.value_counts().to_dict())
print("finished")
