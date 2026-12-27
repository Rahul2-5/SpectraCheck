"""usage: unseen.py MODEL ...   How well are AI tools found that the model has never seen? For models trained with without=<the families below>: all their training pictures are a test here.
At the model's own limit, and at the limit that keeps 95% of the photos for choosing (fair between models)."""
import os, sys; from pathlib import Path
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6", S + "/v6/scripts", S + "/v4"]; import numpy as np, pandas as pd, joblib, ev; from families import family
LEFT = ["HiDream O1", "MAI-Image", "Muse Image", "Luma UNI 1.1", "Hunyuan Image 3", "FIBO 2.0", "SenseNova U1.5", "Reve 2.1", "MiniMax H3", "Kling", "Seedream 4", "Seedream 5", "Recraft 4.1", "ERNIE Image"]
if sys.argv[1:] == ["names"]: print(";".join(LEFT)); sys.exit()
D, X = [], []
for f in ("v4/f/all5", "v4/f/trial5", "v6/t/new_a", "v6/t/new_o"):
    d = pd.read_csv(f"{S}/{f}.csv", keep_default_na=False); x = np.load(f"{S}/{f}.npy", mmap_mode="r"); t = (d.tool if "tool" in d else d.model).map(family); k = np.flatnonzero((t.isin(LEFT) & (d.y == 1)).to_numpy())
    if len(k): q = np.full((len(k), 6, 5, 586), np.nan, np.float32); q[:, : x.shape[1]] = x[k]; X.append(q); D.append(pd.DataFrame({"family": t.iloc[k].to_numpy()}))
D, X = pd.concat(D, ignore_index=True), np.concatenate(X); P0 = []
for n, d, x in ev.sets():
    if n in ("dev", "final", "final5"): k = np.flatnonzero(((d.y == 0) & ~d.group.isin(["graphics"])).to_numpy()); P0.append(np.stack([np.asarray(x[i][[0, 1, 5, 8, 4]]) for i in k]))  # as is, JPEG 90, small, web, chat
P0 = np.concatenate(P0); print(len(D), "pictures from tools left out;", len(P0), "photos"); R = {}
for f in sys.argv[1:]:
    m = joblib.load(f); a, p = ev.prob(m, X), ev.prob(m, P0); n = Path(f).stem; t = np.nanquantile(p[:, 0], .95); c = np.nanquantile(p[:, 1:], .95); R[n] = {"found as is": 100 * np.nanmean(a[:, 0] > .5), "photos kept as is": 100 * np.nanmean(p[:, 0] <= .5), "found at 95% photos": 100 * np.nanmean(a[:, 0] > t), "copies found": 100 * np.nanmean((a[:, 1:] > .5)[np.isfinite(a[:, 1:])]), "copies photos kept": 100 * np.nanmean((p[:, 1:] <= .5)[np.isfinite(p[:, 1:])]), "copies found at 95% photos": 100 * np.nanmean((a[:, 1:] > c)[np.isfinite(a[:, 1:])]), **{"  " + g: 100 * np.nanmean(a[(D.family == g).to_numpy(), 0] > t) for g in LEFT if (D.family == g).any()}}
print(pd.DataFrame(R).round(1).to_string()); print("pictures per family", D.family.value_counts().to_dict())
