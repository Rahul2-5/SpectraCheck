"""usage: final_checks.py <project with trained models> <config>   Validation images only, through the app's own code.
1. the app gives every validation image the score recorded by training; 2. scores after ordinary re-saving."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import hashlib, io, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib, numpy as np, pandas as pd
from PIL import Image
P = Path(sys.argv[1]); CONFIG = sys.argv[2]; sys.path[:0] = [str(P / "src"), str(P)]
import aidetect
from aidetect.features import extract_frequency_features
from aidetect.io_utils import load_config, sha256_of_file
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, resave
from app.backend.demo import DevelopmentDemoService
assert Path(aidetect.__file__).is_relative_to(P)
cfg = load_config(P / CONFIG); A = P / cfg["paths"]["artifacts_root"]; DATA = Path(cfg["paths"]["data_root"])
MODEL = A / "models/frequency_svm.joblib"; choice = json.loads((A / "feature_choice.json").read_text())


def webp(b, q):
    out = io.BytesIO(); Image.open(io.BytesIO(b)).convert("RGB").save(out, "WEBP", quality=q); return out.getvalue()


def scaled(b, f):
    im = Image.open(io.BytesIO(b)).convert("RGB"); size = [round(s * f) for s in im.size]
    if min(size) < cfg["image_size"]: return None
    out = io.BytesIO(); im.resize(size, Image.Resampling.LANCZOS).save(out, "PNG"); return out.getvalue()


def cropped(b):
    """Cut a random part (60 to 90% of each side, at least one patch) out of the image, as a user would."""
    rng = np.random.default_rng(int(hashlib.sha256(b).hexdigest()[:12], 16)); im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = (max(cfg["image_size"], round(side * rng.uniform(.6, .9))) for side in im.size); l, t = int(rng.integers(im.width - w + 1)), int(rng.integers(im.height - h + 1))
    out = io.BytesIO(); im.crop((l, t, l + w, t + h)).save(out, "PNG"); return out.getvalue()


KINDS = {"JPEG quality 85": lambda b: resave(b, SaveSettings(10**6, 10**6, 85, 2)), "JPEG quality 75": lambda b: resave(b, SaveSettings(10**6, 10**6, 75, 2)),
         "JPEG 90 then 80": lambda b: resave(resave(b, SaveSettings(10**6, 10**6, 90, 2)), SaveSettings(10**6, 10**6, 80, 2)),
         "WebP quality 80": lambda b: webp(b, 80), "made 25% smaller": lambda b: scaled(b, .75), "made 25% larger": lambda b: scaled(b, 1.25),
         "cropped": cropped, "cropped, then JPEG 85": lambda b: resave(cropped(b), SaveSettings(10**6, 10**6, 85, 2))}
if os.environ.get("ONLY"): KINDS = {k: f for k, f in KINDS.items() if os.environ["ONLY"] in k}


def start():
    global service, model
    settings = {**load_config(P / "app/backend/settings.yaml"), "research_config": CONFIG, "demo_mode": True, "demo_model_path": str(MODEL.relative_to(P)), "demo_model_sha256": sha256_of_file(MODEL)}
    service = DevelopmentDemoService(P, settings); model = joblib.load(MODEL)


def one(row):
    b = (DATA / row["rel_path"]).read_bytes(); out = {"id": row["id"], "label": row["label"], "app": service.analyze(b)["ai_probability"]}
    for name, change in KINDS.items():
        c = change(b)
        out[name] = np.nan if c is None else model.predict_proba(extract_frequency_features(preprocess_image(c, cfg), cfg, choice["r0"], choice["k_mad"])[None])[0, 1]
    return out


if __name__ == "__main__":
    t = time.time(); s = pd.read_csv(DATA / "splits.csv").merge(pd.read_csv(DATA / "audit/active_manifest.csv")[["id", "rel_path"]], on="id"); s = s[s.split == "val"]
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 4)), initializer=start) as pool: r = pd.DataFrame(pool.map(one, s.to_dict("records"), chunksize=8))
    feats = pd.concat(map(pd.read_parquet, sorted((Path(cfg["paths"]["features_root"]) / "val").glob("*.parquet")))).set_index("id")
    from aidetect.train import make_frequency_matrix
    x, _ = make_frequency_matrix(feats, cfg, r0=choice["r0"], k_mad=choice["k_mad"]); stored = pd.Series(joblib.load(MODEL).predict_proba(x)[:, 1], feats.index)
    print("largest difference between app and training scores:", float(np.abs(r.app.to_numpy() - stored[r.id].to_numpy()).max()))
    y = r.label.to_numpy(); found = {"largest_app_difference": float(np.abs(r.app.to_numpy() - stored[r.id].to_numpy()).max())}
    for name in ["app", *KINDS]:
        p = r[name].to_numpy(); ok = ~np.isnan(p); g = (p > .5) == (y == 1); ai, real = ok & (y == 1), ok & (y == 0)
        found[name] = {"images": int(ok.sum()), "accuracy": float(g[ok].mean()), "ai_found": float(g[ai].mean()), "real_kept": float(g[real].mean()), "photos": int(real.sum()), "balanced": float((g[ai].mean() + g[real].mean()) / 2)}
        print(f"{name:<18} n={ok.sum():>3} accuracy {100*g[ok].mean():6.2f} | AI found {100*g[ai].mean():6.2f} | real kept {100*g[real].mean():6.2f} ({real.sum()} photos)")
    if len(sys.argv) > 3: Path(sys.argv[3]).write_text(json.dumps(found, indent=1)); r.to_csv(sys.argv[3].replace(".json", ".csv"), index=False)
    print(round(time.time() - t), "s")
