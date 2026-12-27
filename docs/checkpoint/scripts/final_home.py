"""Stills for the final check from home videos on Flickr (NExT-QA), made exactly like all other stills. A collection that training does not know. Nothing is measured or scored."""
import sys, io, random, zipfile; S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.argv = ["stills.py", S + "/ds/v6/final/home_videos", ""]; src = open(S + "/v6/stills.py").read(); exec(src[:src.index("J = pd.read_csv(")]); from listing import listing
R = "lmms-lab/NExTQA"; d = listing(R); HELD = {}; real_url, real_file = url, WebFile; Z = zipfile.ZipFile(real_file(real_url(R, d["rev"], "videos.zip"), 2**20)); N = sorted(i.filename for i in Z.infolist() if i.filename.lower().endswith(".mp4") and i.file_size < 12e6); print(len(N), "videos", flush=True)
def url(repo, rev, path): return path
def WebFile(path, size): return io.BytesIO(HELD[path])
out = []; t0 = time.time()
for i, n in enumerate(random.Random(67).sample(N, 110), 1):
    p = f"videos.zip#{n}"; HELD[p] = Z.read(n); out += job(pd.Series(dict(repo=R, rev=d["rev"], path=p, label="real", model="home videos from Flickr (NExT-QA)", use="final", n=1))); del HELD[p]
    if i % 20 == 0 or i == 110: x = pd.DataFrame(out); x[x.file != ""].drop_duplicates("file").to_csv(T / "index.csv", index=False); print(i, "videos", int((x.file != "").sum()), "stills", round(time.time() - t0), "s", flush=True)
x = pd.read_csv(T / "index.csv"); print(x[["width", "height"]].value_counts().head(8).to_dict(), x["copy"].str[:4].value_counts().to_dict(), x.kind.value_counts().to_dict() if "kind" in x else "")
