"""usage: big_get.py <docci|flickr2k> <out>   Large real photos, saved unchanged."""
import random, sys, tarfile, urllib.request, zipfile
from pathlib import Path, PurePosixPath
src, out = sys.argv[1], Path(sys.argv[2]) / sys.argv[1]; out.mkdir(parents=True, exist_ok=True); n = 0
if src == "docci":
    with urllib.request.urlopen("https://storage.googleapis.com/docci/data/docci_images.tar.gz", timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            if m.isfile() and PurePosixPath(m.name).suffix.lower() in (".jpg", ".jpeg", ".png") and not PurePosixPath(m.name).name.startswith("."):
                (out / f"{n:03d}{PurePosixPath(m.name).suffix.lower()}").write_bytes(t.extractfile(m).read()); n += 1
                if n == 1: print(m.name, m.size)
                if n >= 150: break
else:
    from huggingface_hub import HfFileSystem
    with HfFileSystem(token=False).open("datasets/yangtao9009/Flickr2K/Flickr2K.zip", block_size=2**22) as f:
        z = zipfile.ZipFile(f); names = sorted(x for x in z.namelist() if x.lower().endswith((".png", ".jpg")) and "__MACOSX" not in x); print(len(names), names[0])
        for x in random.Random(42).sample(names, 40): (out / f"{n:03d}{PurePosixPath(x).suffix.lower()}").write_bytes(z.read(x)); n += 1
print(src, n, "files", round(sum(p.stat().st_size for p in out.iterdir()) / 1e6), "MB")
