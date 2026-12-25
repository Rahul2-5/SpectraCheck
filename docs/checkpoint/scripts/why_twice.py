"""usage: why_twice.py [images per class]   WHY does saving twice hide AI images? One model fitted on 2/3 of the TRAINING images ("now" copies), scored on images of the other third after different saves.
Prints: AI found / real kept, and the mean change of the finest block-spectrum power against a single save."""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys, time; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/acc"); sys.argv, given = sys.argv[:1] + ["now"], sys.argv[1:]
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import twice_cv as T
from aidetect.features import extract_frequency_features
from aidetect.preprocess import preprocess_image
from aidetect.resaved_copies import SaveSettings, resave
data = T.D / "r2/data"; cfg = T.cfg; B = 10**6; n = int(given[0]) if given else 250
photo = lambda q, s=2: SaveSettings(500, 375, q, s)
WAYS = {"as it is": [], "80": [(B, 80)], "90>80": [(B, 90), (B, 80)], "95>80": [(B, 95), (B, 80)], "92>80": [(B, 92), (B, 80)], "88>80": [(B, 88), (B, 80)], "85>80": [(B, 85), (B, 80)], "80>80": [(B, 80), (B, 80)], "75>80": [(B, 75), (B, 80)],
        "95>90": [(B, 95), (B, 90)], "90>85": [(B, 90), (B, 85)], "90>70": [(B, 90), (B, 70)], "cut 80": [(500, 80)], "cut 90>80": [(500, 90), (B, 80)], "90, cut, 80": [(B, 90), (500, 80)], "90>80 colour kept": [(B, 90, 0), (B, 80, 0)]}


def one(job):
    way, rel = job; b = (data / rel).read_bytes()
    for size, q, *sub in WAYS[way]: b = resave(b, SaveSettings(size if size == B else 500, size if size == B else 375, q, sub[0] if sub else 2))
    return extract_frequency_features(preprocess_image(b, cfg), cfg, 120, 5)


if __name__ == "__main__":
    t = time.time(); tr, te = list(StratifiedKFold(3, shuffle=True, random_state=42).split(T.X, T.y))[0]; path = T.S / "now_fold0.joblib"
    if not path.exists(): joblib.dump(T.fit("now", T.ids[tr]), path)
    m = joblib.load(path); print("model ready", round(time.time() - t), "s", flush=True)
    rows = pd.read_csv(data / "audit/active_manifest.csv").set_index("id").loc[T.ids[te]]; pick = pd.concat([rows[rows.label == 1].head(n), rows[rows.label == 0].head(n // 2)]); y = pick.label.to_numpy()
    with ProcessPoolExecutor(4) as pool: V = np.stack(list(pool.map(one, [(w, r) for w in WAYS for r in pick.rel_path], chunksize=16))).reshape(len(WAYS), len(pick), -1)
    np.savez(T.S / "why_twice.npz", V=V, y=y)
    for w, v in zip(WAYS, V):
        s = m.decision_function(v); print(f"{w:<18} AI found {100 * (s[y == 1] > 0).mean():5.1f}  real kept {100 * (s[y == 0] <= 0).mean():5.1f}  median margin AI {np.median(s[y == 1]):+.2f}", flush=True)
    print(round(time.time() - t), "s")
