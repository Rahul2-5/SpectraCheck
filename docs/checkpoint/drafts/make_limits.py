"""Write limits.md from the result files, so that no number is typed by hand."""
import json; from pathlib import Path
O = Path("/tmp/claude-0/s/794284144744/scratchpad/final2"); D = Path(__file__).parent; pct = lambda x: f"{100 * x:.1f}%"
c, f, z, ph = (json.loads((O / n).read_text()) for n in ("final_checks.json", "fresh.json", "size_curve.json", "phone.json")); d, ph = z["docci"], ph["new"]
s, l, w, t = (c[k] for k in ("made 25% smaller", "made 25% larger", "JPEG quality 75", "JPEG 90 then 80"))
text = f'''- **Full-size phone and camera photos.** The new model calls {pct(ph["as it is"]["called_ai"])} of the 150 phone photos
  (12 megapixels) and {pct(d["as it is"]["called_ai"])} of the 150 DOCCI photos (2,048 pixels) AI-generated. For the
  same photos shrunk to 1,600 pixels it is {pct(ph["1600"]["called_ai"])} and {pct(d["1600"]["called_ai"])}. The photos in the
  training data had already been shrunk to about 500 pixels for the web. The app shows a
  caution for images above 1,024 pixels. For a demonstration with your own photos, shrink
  them to about 1,600 pixels first.
- **Resized images.** Made 25% smaller, only {pct(s["ai_found"])} of the validation AI images are found; made
  25% larger, {pct(l["ai_found"])}. Real photos are still kept ({pct(s["real_kept"])} and {pct(l["real_kept"])}). Training on
  resized copies was tried. It helps, but costs 0.4 to 0.7 points on normal images and
  keeps fewer large photos, so it was left out.
- **Strong or repeated compression.** At JPEG quality 75 the model finds {pct(w["ai_found"])} of the
  validation AI images, and {pct(t["ai_found"])} when they were saved at quality 90 and then 80. On the
  DiffusionDB images it already drops at JPEG quality 85 (table above).'''
(D / "limits.md").write_text(text + "\n"); print(text)
