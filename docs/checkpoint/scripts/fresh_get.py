"""usage: fresh_get.py <source> <out>   A second sample, from other files (or later parts) of the same public datasets."""
import random, sys, tarfile, urllib.request, zipfile
from pathlib import Path, PurePosixPath
src, out = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]; out.mkdir(parents=True, exist_ok=True); n = 0; rnd = random.Random(2026)
if src == "docci":
    seen = 0
    with urllib.request.urlopen("https://storage.googleapis.com/docci/data/docci_images.tar.gz", timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            p = PurePosixPath(m.name)
            if m.isfile() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("."):
                seen += 1
                if seen <= 150: continue
                (out / f"{n:03d}{p.suffix.lower()}").write_bytes(t.extractfile(m).read()); n += 1
                if n >= 150: break
else:
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=False)
    if src in ("diffusiondb", "flickr2k"):
        path, count = {"diffusiondb": ("datasets/poloclub/diffusiondb/images/part-000002.zip", 150), "flickr2k": ("datasets/yangtao9009/Flickr2K/Flickr2K.zip", 40)}[src]
        with fs.open(path, block_size=2**22) as f:
            z = zipfile.ZipFile(f); names = sorted(x for x in z.namelist() if x.lower().endswith((".png", ".webp", ".jpg")) and "__MACOSX" not in x)
            if src == "flickr2k": names = sorted(set(names) - set(random.Random(42).sample(names, 40)))  # not the first sample
            for x in rnd.sample(names, count): (out / f"{n:03d}{PurePosixPath(x).suffix.lower()}").write_bytes(z.read(x)); n += 1
    else:
        import pyarrow.parquet as pq
        path = {"coco": "datasets/detection-datasets/coco/data/train-00001-of-00040-2c2b33b9504aa843.parquet", "food101": "datasets/ethz/food101/data/train-00001-of-00008.parquet", "pets": "datasets/timm/oxford-iiit-pet/data/test-00000-of-00001.parquet"}[src]
        with fs.open(path, block_size=2**22) as f:
            p = pq.ParquetFile(f); rows = [r["bytes"] for g in rnd.sample(range(p.num_row_groups), min(3, p.num_row_groups)) for r in p.read_row_group(g, columns=["image"]).column("image").to_pylist()]
            for b in rnd.sample(rows, min(150, len(rows))): (out / f"{n:03d}.{'png' if b[:4] == bytes([137, 80, 78, 71]) else 'jpg'}").write_bytes(b); n += 1
print(src, n, "files", round(sum(q.stat().st_size for q in out.iterdir()) / 1e6), "MB")
