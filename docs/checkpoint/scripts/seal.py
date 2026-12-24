import sys, pandas as pd, io
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, JpegImagePlugin
D = Path(sys.argv[1]); src = D / "r2src" / "main"
a = pd.read_csv(D / "active_manifest.csv", dtype={"id": str, "group_id": str})
s = pd.read_csv(D / "splits.csv", dtype={"id": str, "group_id": str})
m = s.merge(a.drop(columns=["label", "group_id"]), on="id", validate="one_to_one")
m["rel_path"] = m.rel_path.str.removeprefix("main/")
keep = m[m.split.isin(["train", "val"])].sort_values(["split", "id"]).reset_index(drop=True)
kept, gone = set(keep.rel_path), 0
for p in list((src / "real").iterdir()) + list((src / "ai").iterdir()):   # my own scratch copy: keep only train/val
    if p.relative_to(src).as_posix() not in kept: p.unlink(); gone += 1
keep.to_csv(D / "trainval.csv", index=False)
print("kept", len(kept), "removed from scratch copy", gone, "test files left:", sum((src / r).exists() for r in m[m.split == "test"].rel_path))
tr = keep[(keep.split == "train")]
def look(r):
    with Image.open(src / r.rel_path) as im:
        return dict(sub=JpegImagePlugin.get_sampling(im) if im.format == "JPEG" else None, mode=im.mode, prog=bool(im.info.get("progressive")), w=im.width, h=im.height, dx=((im.width-256)//2) % 8, dy=((im.height-256)//2) % 8)
rows = [r for r in tr.itertuples()]
with ThreadPoolExecutor(4) as ex: info = pd.DataFrame(list(ex.map(look, rows)))
info["label"] = tr.label.to_numpy()
aud = pd.read_csv(D / "original_audit.csv", dtype={"id": str}).set_index("id").loc[tr.id]
info["q"] = aud.jpeg_quality.to_numpy(); info["mae"] = aud.jpeg_quality_table_mae.to_numpy()
r = info[info.label == 0]
print("real JPEG quality:", r.q.describe(percentiles=[.05,.1,.25,.5,.75,.9]).round(1).to_dict())
print("most common qualities:", r.q.value_counts().head(8).to_dict())
print("subsampling (0=4:4:4,1=4:2:2,2=4:2:0):", r["sub"].value_counts().to_dict(), "progressive:", int(r.prog.sum()), "modes:", r["mode"].value_counts().to_dict())
print("real sizes:", Counter(zip(r.w, r.h)).most_common(6), "| min side median", r[["w","h"]].min(axis=1).median())
print("JPEG grid offset inside the crop (dx,dy) already aligned 0,0:", float(((r.dx==0)&(r.dy==0)).mean()))
g = info[info.label == 1]; print("AI modes/sizes:", g["mode"].value_counts().to_dict(), Counter(zip(g.w, g.h)).most_common(3))
