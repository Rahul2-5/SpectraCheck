"""Perceptual hash and brightness of the new training pictures while they are on disk (to find near copies later, and black frames)."""
import sys, os; os.environ["OMP_NUM_THREADS"] = "1"; import numpy as np, pandas as pd; from PIL import Image, ImageOps; from scipy.fft import dctn; Image.MAX_IMAGE_PIXELS = None; S = "/tmp/claude-0/s/794284144744/scratchpad/v6/"
def one(f):
    try:
        with Image.open(f) as i: i.draft("RGB", (256, 256)); g = ImageOps.exif_transpose(i).convert("L"); a = np.asarray(g.resize((32, 32), Image.LANCZOS, reducing_gap=2.0), float); b = np.asarray(g.resize((128, 128), Image.BILINEAR, reducing_gap=1.0), float)
        c = dctn(a, norm="ortho")[:8, :8].ravel(); return "".join("1" if x else "0" for x in c > np.median(c[1:])), round(b.mean(), 1), round(b.std(), 1)
    except Exception: return "", 0, 0
for n in sys.argv[1:]:
    d = pd.read_csv(S + f"idx/{n}/index.csv", keep_default_na=False); d["phash"], d["mean"], d["std"] = zip(*map(one, d.file)); d[["file", "label", "model", "phash", "mean", "std"]].to_csv(S + f"idx/{n}/look.csv", index=False); print(n, len(d), "nearly black or flat:", int((d["std"] < 8).sum()), d[d["std"] < 8].model.value_counts().to_dict(), flush=True)
