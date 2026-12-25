"""Recompute random extra patches from the original images with separate code (plain Pillow crop and save) and compare with the stored features."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import io, sys; from pathlib import Path
P = Path("/content/ai-image-fft-detector"); sys.path[:0] = [str(P / "src"), str(P)]
import numpy as np, pandas as pd
from PIL import Image, ImageOps
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import plan_patches
from aidetect.train import make_frequency_matrix
cfg = load_config(P / "config_r2_blocks.yaml"); D = Path("/content/drive/MyDrive/aidetect"); data = D / "r2/data"
f = pd.concat(map(pd.read_parquet, sorted((D / "r2_blocks/features/train_patches").glob("*.parquet"))), ignore_index=True); m = pd.read_csv(data / "audit/active_manifest.csv").set_index("rel_path"); s = pd.read_csv(data / "splits.csv").set_index("id").split
src = m.loc[f.rel_path]; whole = (src.source_width // 256 * (src.source_height // 256)).to_numpy()
print("patches", len(f), "| per class", f.label.value_counts().to_dict(), "| source images", f.groupby("label").rel_path.nunique().to_dict(), "| only training images:", bool((s.loc[src.id].to_numpy() == "train").all()), "| labels match:", bool((src.label.to_numpy() == f.label.to_numpy()).all()), "| fewest whole patches:", whole.min(), "| duplicate ids:", int(f.id.duplicated().sum()))
per = f.groupby(["label", "rel_path"]).size(); print("patches per image, real:", sorted(per.loc[0].unique()), "| AI:", sorted(per.loc[1].unique()))
rows = pd.read_csv(data / "audit/active_manifest.csv").merge(pd.read_csv(data / "splits.csv")[["id", "split"]], on="id"); rows = rows[rows.split == "train"].sort_values("id"); plan, kinds = plan_patches(rows, cfg); assert sorted(plan.id) == sorted(f.id)
web = np.array([kinds.settings[i].quality is not None for i in f.id]); print("saved for the web:", {int(l): float(web[f.label == l].mean()) for l in (0, 1)}, "| qualities", min(k.quality for k in kinds.settings.values() if k.quality), "to", max(k.quality for k in kinds.settings.values() if k.quality))
x, names = make_frequency_matrix(f, cfg, r0=120, k_mad=5); worst = 0
for i in np.random.default_rng(1).choice(len(f), 60, replace=False):
    k = kinds.settings[f.id[i]]; im = ImageOps.exif_transpose(Image.open(data / f.rel_path[i])).convert("RGB"); left, top = int(k.place[0] * (im.width - 255)), int(k.place[1] * (im.height - 255)); c = im.crop((left, top, left + 256, top + 256)); o = io.BytesIO()
    c.save(o, "PNG") if k.quality is None else c.save(o, "JPEG", quality=k.quality, subsampling=2); worst = max(worst, float(np.abs(extract_frequency_features(preprocess_image(o.getvalue(), cfg), cfg, 120, 5) - x[i]).max()))
print("60 patches recomputed; largest difference:", worst)
