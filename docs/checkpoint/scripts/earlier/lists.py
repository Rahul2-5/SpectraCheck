"""usage: lists.py OUT.csv.gz   The list of training images: the old list plus the new sources."""
import sys; from pathlib import Path; import pandas as pd; S = Path("/tmp/claude-0/s/794284144744/scratchpad")
old = pd.read_csv("/home/user/SpectraCheck/docs/newer_tools_study/training_images.csv.gz", keep_default_na=False); old = old[~old.source.isin(["rapidata", "flickr", "newer_tools", "earlier_checks", "made_by_people"])]
used = pd.read_csv(S / "v4/f/new_a.csv", keep_default_na=False); names = set(used.file.map(lambda x: Path(x).name)); rd = lambda p: pd.read_csv(p, keep_default_na=False)
r = pd.concat([rd(S / "ds/v4/train/rapidata/index.csv"), rd(S / "ds/indep/rapidata/index.csv")]).assign(source="rapidata"); r = r[r.file.isin(names | set(rd(S / "ds/indep/rapidata/index.csv").file))]
f = rd(S / "ds/v4/train/photos/index.csv"); f = f[f.file.isin(names)].assign(source="flickr", part=lambda d: d.source_path, model="flickr")
o = rd(S / "ds/v4/train/other/index.csv"); o = o[o.file.isin(names)].assign(part=lambda d: d.source + "/" + d.source_path); o["source"] = "newer_tools"
e = rd(S / "v4/older_places.csv").assign(source="earlier_checks"); e["model"] = e.model.replace({"diffusiondb": "Stable Diffusion (DiffusionDB)", "hdrplus": "HDR+ phone photos"})
g = rd(S / "ds/v5/train/graphics/index.csv").assign(source="made_by_people")
# the file name is the start of the hash everywhere
for d in (r, f, o, e, g): bad = d[d.file.map(lambda x: x.split(".")[0]) != d.sha256.str[:20]]; print(d.source.iloc[0], len(d), "names that are no hash:", len(bad)); d["file"] = [s[:20] + Path(x).suffix for s, x in zip(d.sha256, d.file)]
c = ["file", "label", "model", "source", "part"]; d = pd.concat([old[c], r[c], f[c], o[c], e[c], g[c]], ignore_index=True); assert not d.file.duplicated().any(); d = d.sort_values(["source", "part", "file"]); d.to_csv(sys.argv[1], index=False, compression={"method": "gzip", "mtime": 0}); print(len(d), d.groupby(["source", "label"]).size().to_dict(), Path(sys.argv[1]).stat().st_size // 1000, "kB")
