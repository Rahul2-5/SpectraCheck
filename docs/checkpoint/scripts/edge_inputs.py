"""usage: edge_inputs.py <base url>   Unusual but valid uploads must give a finite score; invalid ones a clear message."""
import io, json, math, sys, urllib.error, urllib.request
import numpy as np
from PIL import Image, ImageDraw
rng = np.random.default_rng(0); noise = rng.integers(0, 256, (400, 400, 3), np.uint8)
def save(im, kind, **k): b = io.BytesIO(); im.save(b, kind, **k); return b.getvalue()
shot = Image.new("RGB", (900, 600), "white"); d = ImageDraw.Draw(shot)
for i in range(18): d.text((40, 30 + 30 * i), "Some text on a white page, line %d, like a screenshot" % i, fill="black")
photo = Image.open(sys.argv[2]).convert("RGB")
cases = {"white": save(Image.new("RGB", (512, 512), "white"), "PNG"), "black": save(Image.new("RGB", (512, 512)), "PNG"), "noise": save(Image.fromarray(noise), "PNG"), "screenshot of text": save(shot, "PNG"),
         "greyscale jpeg": save(photo.convert("L"), "JPEG", quality=90), "transparent png": save(photo.convert("RGBA"), "PNG"), "palette png": save(photo.convert("P"), "PNG"), "cmyk jpeg": save(photo.convert("CMYK"), "JPEG", quality=90), "webp": save(photo, "WEBP", quality=85),
         "exactly 256": save(photo.crop((0, 0, 256, 256)), "PNG"), "255 wide": save(photo.crop((0, 0, 255, 300)), "PNG"), "not an image": b"hello" * 100, "cut off jpeg": save(photo, "JPEG")[:4000], "gif": save(photo.convert("P"), "GIF")}
bad = 0
for name, payload in cases.items():
    try:
        with urllib.request.urlopen(urllib.request.Request(sys.argv[1] + "/api/analyze", data=payload, method="POST"), timeout=30) as r: code, body = r.status, json.load(r)
    except urllib.error.HTTPError as e: code, body = e.code, json.load(e)
    p = body.get("ai_probability"); print(f"{name:<20} {code} {body.get('label')} {p if p is None else round(p, 4)} {'' if code == 200 else body}")
    bad += (code == 200 and not (p is not None and math.isfinite(p) and 0 <= p <= 1)) or code >= 500
print("problems:", bad)
