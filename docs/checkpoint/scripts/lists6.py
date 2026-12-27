"""usage: lists6.py OUT.csv.gz SET ...   The list of training pictures: the present list with full addresses, plus the new sets of the chosen model."""
import sys; from pathlib import Path; import pandas as pd; S = Path("/tmp/claude-0/s/794284144744/scratchpad"); rd = lambda p: pd.read_csv(p, keep_default_na=False)
old = rd("/home/user/SpectraCheck/docs/newer_tools_study/training_images.csv.gz"); OF = "ComplexDataLab/OpenFake@d55c35d7425ae688a161c5026000352e0e91d331/"
P = {"openfake": OF, "rapidata": "Rapidata/text-to-image-human-feedback-benchmark@1fbf36fb97f6d9dbc8848d500ed88224dac1ffc9/", "flickr": "common-canvas/commoncatalog-cc-by@80f50fe4a1ca937f37a11be3f8eee5199d776ff3/"}
if not old.part.str.startswith(OF).any(): old["part"] = [P.get(s, "") + p for s, p in zip(old.source, old.part)]
SOURCE = {"graphics": "graphics", "video": "videos", "reddit": "reddit", "cfe": "forensics", "coco": "coco", "cc": "flickr", "gs": "large_ai_pictures"}; new = []
for n in sys.argv[2:]:
    d = rd(S / f"v6/t/{n}.csv"); d["source"] = SOURCE[n]; d["model"] = d.tool; assert (d.file.map(lambda f: Path(f).stem) == d.sha256.str[:20]).all(), n
    if n == "reddit": d["part"] = OF + d.part; d["model"] = d.tool + ", r/" + d.subreddit
    if n == "gs": d["part"] = d.part.str.replace("#./", "#", regex=False) if False else d.part
    new.append(d)
c = ["file", "label", "model", "source", "part"]; a = pd.concat([old[c], *[d[c] for d in new]], ignore_index=True); k = a.file.map(lambda f: Path(f).stem); assert not k.duplicated().any(), a[k.duplicated(keep=False)].head(); a = a.sort_values(["source", "part", "file"])
bad = a[(a.part != "") & ~a.part.str.match(r"(https://|[^@/]+/[^@/]+@[0-9a-f]{40}/)")]; print("addresses of another form:", len(bad), bad.part.head(3).tolist()); a.to_csv(sys.argv[1], index=False, compression={"method": "gzip", "mtime": 0}); print(len(a), a.groupby(["source", "label"]).size().to_dict(), Path(sys.argv[1]).stat().st_size // 1000, "kB")
