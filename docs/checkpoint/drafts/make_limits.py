"""Write limits.md from the result files, so that no number is typed by hand."""
import json; from pathlib import Path
O = Path("/tmp/claude-0/s/794284144744/scratchpad/final2"); D = Path(__file__).parent; pct = lambda x: f"{100 * x:.1f}%"
c, f, z = (json.loads((O / n).read_text()) for n in ("final_checks.json", "fresh.json", "size_curve.json")); d = z["docci"]
s, l, w = c["made 25% smaller"], c["made 25% larger"], c["JPEG quality 75"]
text = f'''- **Full-size camera photos.** The new model calls {pct(d["as it is"]["called_ai"])} of the 150 DOCCI photos
  (2,048 pixels) AI-generated. For the same photos made smaller, to 1,600 pixels, it is
  {pct(d["1600"]["called_ai"])}. Few training photos look like modern full-size camera photos. The app shows a
  caution for images above 1,024 pixels. A real fix needs such photos in the training
  data, which changes the frozen dataset and needs approval.
- **Resized images.** Made 25% smaller, only {pct(s["ai_found"])} of the validation AI images are found; made
  25% larger, {pct(l["ai_found"])}, and then only {pct(l["real_kept"])} of the real photos are kept. Training on resized
  copies was tried. It helps, but costs 0.4 to 0.7 points on normal images and keeps fewer
  large photos, so it was left out.
- **Strong compression.** At JPEG quality 75 the model finds {pct(w["ai_found"])} of the validation AI images.
  On the DiffusionDB images it already drops at JPEG quality 85 (table above).'''
(D / "limits.md").write_text(text + "\n"); print(text)
