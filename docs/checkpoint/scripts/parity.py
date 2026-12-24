"""Repository features against the experiment's, and against the previous commit, on real training images."""
import sys, time, json, subprocess
import numpy as np, pandas as pd
from pathlib import Path
import lab, cv
import aidetect, aidetect.features as new, aidetect.feature_extraction as fe
from aidetect.block_spectrum import block_feature_names
from aidetect.io_utils import load_config
from aidetect.preprocess import preprocess_image
R = Path("/home/user/SpectraCheck"); D = lab.D; assert Path(aidetect.__file__).is_relative_to(R), aidetect.__file__
old_cfg, cfg = load_config(R / "config_r2_fast_rf_t4.yaml"), load_config(R / "config_r2_blocks.yaml")
import importlib.util
def old_module(name):
    p = Path("/tmp/claude-0/s/794284144744/scratchpad/final/src/aidetect") / f"{name}.py"; spec = importlib.util.spec_from_file_location(f"old_{name}", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
oldf, olde = old_module("features"), old_module("feature_extraction")
print("features:", len(new.feature_names(old_cfg)), "with the old config,", len(new.feature_names(cfg)), "with the new one"); assert new.feature_names(old_cfg) == oldf.feature_names(old_cfg)
f = pd.read_csv(D / "trainval.csv", dtype={"id": str}); pick = f[f.split == "train"].groupby("label").sample(20, random_state=1)
V, B = cv.load(D / "v2_std.npz"), cv.load(D / "b_std.npz"); pos = {k: i for i, k in enumerate(V["id"])}
exp = np.column_stack([lab.cep(V[f"{k}{n}e6"], n, 17 if n == 32 else None) for n in (8, 16, 32) for k in "LS"]); worst = worst68 = 0; t = 0
for r in pick.itertuples():
    b = (D / "r2src/main" / r.rel_path).read_bytes(); x = preprocess_image(b, cfg); assert np.array_equal(x, preprocess_image(b, old_cfg))
    s = time.perf_counter(); a = new.extract_frequency_features(x, cfg, 120, 5); t += time.perf_counter() - s
    worst = max(worst, np.abs(a[68:] - exp[pos[r.id]]).max()); worst68 = max(worst68, np.abs(a[:68] - B["base68"][pos[r.id]]).max())
    assert np.array_equal(new.extract_frequency_features(x, old_cfg, 120, 5), oldf.extract_frequency_features(x, old_cfg, 120, 5))
    i = {"id": r.id, "label": r.label, "split": "train", "rel_path": "x", "group_id": "g"}; k = [3, 4, 5, 6, 8]
    n, o = fe._row_from_summary(i, fe.summarize_preprocessed_image(x, old_cfg), k), olde._row_from_summary(i, olde.summarize_preprocessed_image(x, old_cfg), k); assert list(n) == list(o) and n == o
print(f"{len(pick)} images: old config identical; largest difference from the experiments {worst:.1e} (blocks), {worst68:.1e} (first 68); {t/len(pick)*1000:.0f} ms per image")
