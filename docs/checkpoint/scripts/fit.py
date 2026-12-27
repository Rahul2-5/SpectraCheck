"""usage: fit.py NAME [seed=N] [mix=0.2] [drop=0.1] [real=70,12,18] [ai=84,13,3] [patch=256,64,0.01,12] [image=256,64,0.1,16] [without=FAMILY;FAMILY...] [old5] SET ...
Train one candidate with the study's new script on the tables in v6/t/. without= leaves families of AI tools out; old5 ignores the posted version (as the present model was trained)."""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6/scripts", S + "/v6"]; import numpy as np, train; t = time.time(); name, rest = sys.argv[1], sys.argv[2:]; out = []; share = {}; extra = {}; net_seed = train.SEED; five = "old5" in rest
for x in [a for a in rest if "=" in a]:
    k, v = x.split("=", 1)
    if k == "without": out = v.split(";")
    elif k in ("real", "ai"): share[1 if k == "ai" else 0] = dict(zip(("picture", "still", "graphic"), map(float, v.split(","))))  # how much each kind of picture counts, in percent
    elif k in ("mix", "drop"): extra[k] = float(v)  # blend pairs of rows (Beta(v, v)); hide this share of the measurements
    elif k == "seed":  # another start and order for the networks; the pictures kept aside stay the same
        net_seed = int(v); fit0 = train.fit_network
        def again(*a, _s=int(v), **w):
            old, train.SEED = train.SEED, _s
            try: return fit0(*a, **w)
            finally: train.SEED = old
        train.fit_network = again
    else: *l, a, e = v.split(","); train.NETWORKS[k] = {"layers": tuple(map(int, l)), "alpha": float(a), "epochs": int(e)}
class Some(train.Images):
    def __init__(self, prefixes):
        super().__init__(prefixes)
        if five: self.measured[:, 5] = False
        if out:
            from families import family; self.table["tool"] = self.table.tool.fillna(self.table.model) if "tool" in self.table else self.table.model; f = self.table.tool.map(family); drop = (f.isin(out) & (self.table.y == 1)).to_numpy(); assert set(out) <= set(f), set(out) - set(f); self.measured[drop] = False; print("left out", int(drop.sum()), "pictures of", sorted(set(self.table.tool[drop])), flush=True)
        used = self.measured.any(1); self.table = self.table[used].reset_index(drop=True); self.measured = self.measured[used]; open(f"{S}/v6/m/{name}.aside.txt", "w").write("\n".join(self.table.file[np.random.default_rng(train.SEED).random(len(self.table)) < train.KEPT_ASIDE])); print(len(self.table), "pictures;", int(self.table.y.sum()), "AI;", self.table.model.nunique(), "groups; versions", self.measured.sum(0).tolist(), flush=True)
def noisy_fit(steps, rows, labels, weight, layers, alpha, epochs):
    """train.fit_network, but the rows are blended or partly hidden before the network sees them."""
    import copy; from sklearn.neural_network import MLPClassifier; from sklearn.pipeline import Pipeline
    network = MLPClassifier(layers, alpha=alpha, batch_size=512, learning_rate_init=0.001, random_state=net_seed); rng, average, sh = np.random.default_rng(net_seed), None, weight / weight.sum()
    for epoch in range(epochs):
        drawn = rng.choice(len(rows), len(rows), p=sh)
        for start in range(0, len(drawn), 50_000):
            some = drawn[start : start + 50_000]; X, y = rows[some].astype(np.float32), labels[some]
            if "mix" in extra: l = rng.beta(extra["mix"], extra["mix"], len(X)).astype(np.float32); X = l[:, None] * X + (1 - l[:, None]) * np.roll(X, 1, 0); y = np.where(rng.random(len(y)) < l, y, np.roll(y, 1))
            if "drop" in extra: X *= (rng.random(X.shape, dtype=np.float32) >= extra["drop"]) * np.float32(1 / (1 - extra["drop"]))
            network.partial_fit(X, y, classes=[0, 1])
        count = epoch + 1 - epochs // 2
        if count == 1: average = copy.deepcopy(network)
        elif count > 1:
            for mean, latest in zip(average.coefs_ + average.intercepts_, network.coefs_ + network.intercepts_): mean += (latest - mean) / count
    return Pipeline([*steps, ("network", average)])
if extra: train.fit_network = noisy_fit
def kinds(t):
    n = [os.path.basename(p) for p in train_sets]; part = t.part.map(lambda i: n[i]); return np.where(part.isin(["g_train", "graphics"]), "graphic", np.where(part.eq("video") | t.model.str.contains("video still"), "still", "picture"))
base = train.image_weights
def weights(images, used):
    w = base(images, used); k = kinds(images); y = images.y.to_numpy()
    for l in (0, 1):
        total = w[(y == l) & used].sum(); now = {q: round(100 * w[(y == l) & used & (k == q)].sum() / total) for q in ("picture", "still", "graphic")}
        for q, percent in share.get(l, {}).items(): z = (y == l) & (k == q); w[z] *= percent / 100 * total / w[z & used].sum()
        print("AI" if l else "real", "counts in percent before", now, "after", {q: round(100 * w[(y == l) & used & (k == q)].sum() / w[(y == l) & used].sum()) for q in now}, flush=True)
    return w
train.image_weights = weights; train_sets = [a for a in rest if "=" not in a and a != "old5"]
train.Images = Some; sys.argv = ["train.py", f"{S}/v6/m/{name}.joblib", *[f"{S}/v6/t/{a}" for a in rest if "=" not in a and a != "old5"]]; print(name, train.NETWORKS, flush=True); train.main(); print("seconds", round(time.time() - t))
