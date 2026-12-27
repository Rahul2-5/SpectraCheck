"""usage: coco.py PARTS   More small everyday photos from the web (COCO, mostly Flickr) for training: up to 700 per part, original bytes, addresses kept."""
import sys, io, os, hashlib, random, time; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from grab import WebFile, pq, url, listing; import pandas as pd; from PIL import Image; from pathlib import Path
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); T = S / "ds/v6/coco"; T.mkdir(parents=True, exist_ok=True); I = S / "v6/idx/coco"; I.mkdir(parents=True, exist_ok=True); R = "detection-datasets/coco"; d = listing(R); fs = sorted(f[0] for f in d["files"] if f[0].startswith("data/train") and f[0].endswith(".parquet") and "00001-of" not in f[0]); r = random.Random(68); pick = r.sample(fs, 24)[: int(sys.argv[1])]
O = pd.read_csv(I / "index.csv", keep_default_na=False).to_dict("records") if (I / "index.csv").exists() else []; had = {x["part"].split("#")[0] for x in O}; t0 = time.time(); print(d["rev"], len(fs), "parts", d.get("licence"))
for p in pick:
    a = f"{R}@{d['rev']}/{p}"
    if a in had: continue
    w = WebFile(url(R, d["rev"], p), 2**20); q = pq.ParquetFile(w, buffer_size=2**20, pre_buffer=False); g = r.randrange(q.num_row_groups); n = 0
    for b in q.iter_batches(batch_size=20, row_groups=[g], columns=["image"]):
        for x in b.column(0).to_pylist():
            y = x["bytes"]; h = hashlib.sha256(y).hexdigest()
            with Image.open(io.BytesIO(y)) as im: s, k = im.size, im.format
            if min(s) < 272 or n >= 700: continue
            n += 1; f = T / f"{h[:20]}.{'png' if k == 'PNG' else 'jpg'}"; f.write_bytes(y); O.append(dict(file=str(f), label="real", model="coco", part=f"{a}#{g}", sha256=h, width=s[0], height=s[1], bytes=len(y)))
        if n >= 700: break
    print(p, "group", g, "of", q.num_row_groups, "rows", q.metadata.row_group(g).num_rows, n, "photos", round(time.time() - t0), "s; read", round(getattr(w, "read_bytes", 0) / 1e6), "MB", {k: v for k, v in vars(w).items() if isinstance(v, (int, float))}, flush=True); pd.DataFrame(O).drop_duplicates("sha256").to_csv(I / "index.csv", index=False)
