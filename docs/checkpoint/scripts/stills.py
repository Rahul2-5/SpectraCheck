"""usage: stills.py OUT JOBS.csv [threads]   Take still pictures from public videos, AI and real treated alike.
JOBS: repo,rev,path,label,model,use,n. Every still is taken at a random moment. In half of them the moment around it is first saved
again as a video (480 to 1080 lines, H.264 at a random quality), like on a social network or from a video editor. Then the still is
saved as PNG (40%), JPEG (50%) or WebP. All random choices depend only on the file's address, never on the class."""
import sys, io, os, zlib, hashlib, time, threading; sys.path[:0] = ["/tmp/claude-0/s/794284144744/scratchpad/v6/py", "/tmp/claude-0/s/794284144744/scratchpad/v6/lib"]; from pathlib import Path; import av, numpy as np, pandas as pd; from PIL import Image; from concurrent.futures import ThreadPoolExecutor; from webfile import WebFile, url
av.logging.set_level(av.logging.PANIC); T = Path(sys.argv[1]); T.mkdir(parents=True, exist_ok=True); L = threading.Lock()
def again(frames, rng, fps):
    """Encode the frames with H.264 at another size and quality and return one of the later ones."""
    w, h = frames[0].width, frames[0].height; lines = int(rng.choice([480, 720, 720, 1080, 1080])); f = lines / min(w, h); W, H = round(w * f / 2) * 2, round(h * f / 2) * 2; how = str(rng.choice(["LANCZOS", "BICUBIC", "BILINEAR"])); crf = int(rng.integers(20, 34)); b = io.BytesIO()
    with av.open(b, "w", format="mp4") as o:
        s = o.add_stream("libx264", rate=max(1, round(fps)), options={"crf": str(crf), "preset": "veryfast", "threads": "1"}); s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for x in frames:
            for p in s.encode(x.reformat(W, H, "yuv420p", interpolation=how)): o.mux(p)
        for p in s.encode(): o.mux(p)
    b.seek(0)
    with av.open(b) as c: v = c.streams.video[0]; v.thread_type = "NONE"; out = [x for x in c.decode(v)]
    k = int(rng.integers(len(out) // 3, len(out))); return out[k].to_image(), f"h264 {W}x{H} crf{crf} {how.lower()} frame{k}"
def job(j):
    out = []
    try:
        with av.open(WebFile(url(j.repo, j.rev, j.path), 2**20)) as c:
            s = c.streams.video[0]; s.thread_type = "NONE"; d = float(c.duration or 0) / 1e6; fps = float(s.average_rate or 24)
            for k in range(int(j.n)):
                rng = np.random.default_rng(zlib.crc32(f"{j.repo}/{j.path}#{k}".encode())); t = float(rng.uniform(.08, .85)) * d; more = rng.random() < .5; c.seek(int(t * 1e6)); it = c.decode(s); fr = []
                for x in it:
                    if x.time is not None and x.time + 1e-6 < t and t - x.time < 12: continue
                    fr.append(x)
                    if len(fr) >= (18 if more else 1): break
                if not fr: continue
                if more: im, note = again(fr, rng, fps)
                else: im, note = fr[0].to_image(), "as in the video"
                g = np.asarray(im.convert("L"), float)
                if min(im.size) < 256 or g.std() < 12 or g.mean() < 12: continue
                b = io.BytesIO(); u = rng.random(); q = int(rng.integers(82, 98))
                if u < .4: im.save(b, "PNG"); e = "png"
                elif u < .9: im.save(b, "JPEG", quality=q, subsampling=int(rng.choice([0, 2, 2]))); e = "jpg"
                else: im.save(b, "WEBP", quality=q); e = "webp"
                h = hashlib.sha256(b.getvalue()).hexdigest()[:20]; (T / f"{h}.{e}").write_bytes(b.getvalue()); out.append(dict(file=f"{h}.{e}", label=j.label, model=j.model, use=j.use, part=f"{j.repo}@{j.rev}/{j.path}#{k}", second=round(t, 2), copy=note, width=im.width, height=im.height, bytes=b.tell()))
    except Exception as e: out.append(dict(file="", label=j.label, model=j.model, use=j.use, part=f"{j.repo}@{j.rev}/{j.path}", copy=repr(e)[:90]))
    return out
J = pd.read_csv(sys.argv[2], keep_default_na=False); t0 = time.time(); R = []; done = set()
if (T / "index.csv").exists(): old = pd.read_csv(T / "index.csv", keep_default_na=False); R = old.to_dict("records"); done = {p.rsplit("#", 1)[0] for p in old.part}
J = J[[f"{a}@{b}/{c}" not in done for a, b, c in zip(J.repo, J.rev, J.path)]]; print(len(J), "videos to do", flush=True)
def save(): x = pd.DataFrame(R); x[x.file != ""].drop_duplicates("file").to_csv(T / "index.csv", index=False)
bad = 0
with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 12) as ex:
    for i, o in enumerate(ex.map(job, J.itertuples()), 1):
        bad += sum(x["file"] == "" for x in o); R += [x for x in o if x["file"]]
        if i % 100 == 0: save(); print(i, "videos", len(R), "stills", bad, "failed", round(time.time() - t0), "s", [x["copy"] for x in o if x["file"] == ""][:1], flush=True)
save(); print("done", len(J), "videos", len(R), "stills", bad, "failed", round(time.time() - t0), "s", flush=True)
