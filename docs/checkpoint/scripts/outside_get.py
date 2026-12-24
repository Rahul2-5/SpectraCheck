"""usage: outside_get.py <source> <out>   Save about 150 original image files from one public dataset, unchanged."""
import io, random, sys, zipfile
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
src, out = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]; out.mkdir(parents=True, exist_ok=True); fs = HfFileSystem(token=False); N = 150
if src == "diffusiondb":
    with fs.open("datasets/poloclub/diffusiondb/images/part-000001.zip", block_size=2**22) as f:
        z = zipfile.ZipFile(f); names = sorted(n for n in z.namelist() if n.lower().endswith((".png", ".webp"))); pick = sorted(random.Random(42).sample(names, N)); print(len(names), "images in the archive")
        for i, n in enumerate(pick): (out / f"{i:03d}{Path(n).suffix}").write_bytes(z.read(n))
else:
    path = {"coco": "datasets/detection-datasets/coco/data/train-00000-of-00040-67e35002d152155c.parquet", "food101": "datasets/ethz/food101/data/train-00004-of-00008.parquet", "pets": "datasets/timm/oxford-iiit-pet/data/train-00000-of-00001.parquet"}[src]
    with fs.open(path, block_size=2**22) as f:
        p = pq.ParquetFile(f); groups = random.Random(42).sample(range(p.num_row_groups), min(4, p.num_row_groups)); print(p.num_row_groups, "row groups of", p.metadata.row_group(0).num_rows, p.schema_arrow.names[:6])
        rows = [r["bytes"] for g in groups for r in p.read_row_group(g, columns=["image"]).column("image").to_pylist()]
        for i, b in enumerate(random.Random(42).sample(rows, min(N, len(rows)))): (out / f"{i:03d}.{'png' if b[:4] == bytes([137, 80, 78, 71]) else 'jpg'}").write_bytes(b)
print(src, len(list(out.iterdir())), "files", round(sum(p.stat().st_size for p in out.iterdir()) / 1e6), "MB")
