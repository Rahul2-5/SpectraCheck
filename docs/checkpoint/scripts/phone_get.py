"""usage: phone_get.py <list.json> <folder> <count>   Random phone photos from Google's HDR+ collection (CC BY-SA 4.0), checked against their published MD5."""
import base64, hashlib, json, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
items = sorted(json.load(open(sys.argv[1])), key=lambda i: i["name"]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pick = [items[i] for i in np.random.default_rng(42).permutation(len(items))[:int(sys.argv[3])]]


def one(job):
    n, i = job; target = out / f"{n:03d}.jpg"
    b = urllib.request.urlopen("https://storage.googleapis.com/hdrplusdata/" + urllib.parse.quote(i["name"]), timeout=60).read()
    assert base64.b64encode(hashlib.md5(b).digest()).decode() == i["md5Hash"] and b[:3] == b"\xff\xd8\xff"; target.write_bytes(b); return len(b)


with ThreadPoolExecutor(8) as pool: sizes = list(pool.map(one, enumerate(pick)))
json.dump([i["name"] for i in pick], open(out.parent / "picked.json", "w")); print(len(sizes), "photos,", round(sum(sizes) / 1e6), "MB")
