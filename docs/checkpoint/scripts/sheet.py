"""usage: sheet.py OUT.jpg SEED COLUMN VALUE ... < index.csv   Contact sheet: one row per value."""
import sys, pandas as pd; from PIL import Image, ImageDraw; o, seed, col, *vals = sys.argv[1:]; d = pd.read_csv(sys.stdin, keep_default_na=False); W = 9; s = Image.new("RGB", (W * 170, len(vals) * 185), "white"); dr = ImageDraw.Draw(s)
for r, v in enumerate(vals):
    x = d[d[col] == v]; x = x.sample(min(W, len(x)), random_state=int(seed)); dr.text((3, r * 185), v[:90], fill="black")
    for c, f in enumerate(x.file): im = Image.open(f).convert("RGB"); im.thumbnail((166, 168)); s.paste(im, (c * 170, r * 185 + 13))
s.save(o, quality=85)
