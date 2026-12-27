"""Train and compare networks from one prepared copy of the training rows in shared memory.
lab.py prep NAME [without=FAMILY;..] SET ...   scale all rows once (in /dev/shm/lab/NAME)
lab.py fit NAME OUT kind=patch layers=256,64 epochs=12 seed=42 [drop=] [hide=] [decay=] [mix=] [end=] [real=70,12,18] [ai=84,13,3]
lab.py show NAME OUT ...                       ranking of single networks on images for choosing
lab.py build NAME MODEL patch=A,B image=C,D    one model from several networks; the vote learns from the pictures set aside"""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "1")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6/scripts", S + "/v6", S + "/v4"]; import numpy as np, pandas as pd, joblib, train, net; from pathlib import Path
from sklearn.metrics import roc_auc_score; from sklearn.linear_model import LogisticRegression; from sklearn.pipeline import Pipeline
ROWS = {"patch": train.patch_rows, "image": train.whole_image}
def prep(name, sets, out=()):
    import ev; t0 = time.time(); D = Path("/dev/shm/lab") / name; D.mkdir(parents=True, exist_ok=True); images = train.Images(sets)
    if out: from families import family; t = images.table; t["tool"] = t.tool.fillna(t.model) if "tool" in t else t.model; f = t.tool.map(family); drop = (f.isin(out) & (t.y == 1)).to_numpy(); assert set(out) <= set(f), set(out) - set(f); images.measured[drop] = False; used = images.measured.any(1); images.table = t[used].reset_index(drop=True); images.measured = images.measured[used]; print("left out", int(drop.sum()), "pictures of", sorted(set(t.tool[drop])), flush=True)
    lab = images.table.y.to_numpy(int); aside = np.random.default_rng(train.SEED).random(len(lab)) < train.KEPT_ASIDE; learn = images.measured & ~aside[:, None]; vote = images.measured & aside[:, None]; info = dict(table=images.table[["file", "label", "model", "part", "y"]], sets=[os.path.basename(s) for s in sets], aside=aside)
    for w, wanted in (("learn", learn), ("vote", vote)): i, v = (np.concatenate(z) for z in zip(*[(a, b) for a, b, _ in images.pieces(wanted)])); info[w] = (i, v)
    print(len(lab), "pictures", int(lab.sum()), "AI; versions", images.measured.sum(0).tolist(), round(time.time() - t0), "s", flush=True)
    for kind, rows_of in ROWS.items():
        per = 5 if kind == "patch" else 1; width = 586 if kind == "patch" else 1172; scaler = train.StandardScaler()
        for _, _, x in images.pieces(learn): scaler.partial_fit(rows_of(x))
        lim = train.FunctionTransformer(np.clip, kw_args={"a_min": -train.LIMIT, "a_max": train.LIMIT}); info[kind] = [("scale", scaler), ("limit", lim)]; tr = lambda x: lim.transform(scaler.transform(rows_of(x.reshape(-1, *x.shape[-2:]))))
        for w, wanted in (("learn", learn), ("vote", vote)):
            out = np.lib.format.open_memmap(D / f"{kind}_{w}.npy", "w+", np.float16, (int(wanted.sum()) * per, width)); at = 0
            for _, _, x in images.pieces(wanted): r = tr(x); out[at : at + len(r)] = r; at += len(r)
        for n, d, x in ev.sets():
            out = np.lib.format.open_memmap(D / f"{kind}_set_{n}.npy", "w+", np.float16, (len(d) * x.shape[1] * per, width))
            for a in range(0, len(d), 500): r = np.asarray(x[a : a + 500]); k = r.shape[0] * r.shape[1] * per; out[a * x.shape[1] * per : a * x.shape[1] * per + k] = tr(r)
        print(kind, "rows ready", round(time.time() - t0), "s", flush=True)
    joblib.dump(info, D / "info.joblib")
def kinds(info):
    part = info["table"].part.map(lambda i: info["sets"][i]); return np.where(part.isin(["g_train", "graphics"]), "graphic", np.where(part.eq("video") | info["table"].model.str.contains("video still"), "still", "picture"))
def weights(info, which, shares):
    t = info["table"]; y = t.y.to_numpy(int); w = train.image_weights(t, ~info["aside"]); k = kinds(info); used = ~info["aside"]
    for l in (0, 1):
        total = w[(y == l) & used].sum()
        for q, percent in shares.get(l, {}).items(): z = (y == l) & (k == q); w[z] *= percent / 100 * total / w[z & used].sum()
    i, v = info[which]; return y[i], train.balance_versions(w[i], y[i], v)
def odds(network, rows):
    out = np.empty(len(rows), np.float32); W, B = network.coefs_, network.intercepts_
    for a in range(0, len(rows), 20000):
        x = np.asarray(rows[a : a + 20000], np.float32)
        for k in range(len(W)): x = x @ W[k] + B[k]; x = np.maximum(x, 0) if k < len(W) - 1 else x
        out[a : a + 20000] = x[:, 0]
    return out
def fit(name, out, opt):
    D = Path("/dev/shm/lab") / name; info = joblib.load(D / "info.joblib"); kind = opt.pop("kind"); per = 5 if kind == "patch" else 1; shares = {}
    for l, q in ((0, "real"), (1, "ai")):
        if q in opt: shares[l] = dict(zip(("picture", "still", "graphic"), map(float, opt.pop(q).split(","))))
    y, w = weights(info, "learn", shares); y, w = y.repeat(per), w.repeat(per); a = dict(layers=(256, 64), epochs=12 if kind == "patch" else 16, seed=42, decay=(0.01 if kind == "patch" else 0.1) / 512); a.update({k: tuple(map(int, v.split(","))) if k == "layers" else int(v) if k in ("epochs", "seed") else float(v) for k, v in opt.items()}); print(out, kind, a, shares, len(y), "rows", flush=True)
    n = net.fit(np.load(D / f"{kind}_learn.npy", mmap_mode="r"), y, w / w.sum(), log=lambda e, l, s: print(e, round(l, 4), round(s), "s", flush=True), **a)
    z = {"vote": odds(n, np.load(D / f"{kind}_vote.npy", mmap_mode="r"))}
    for f in D.glob(f"{kind}_set_*.npy"): z[f.stem.split("_set_")[1]] = odds(n, np.load(f, mmap_mode="r"))
    joblib.dump(dict(kind=kind, network=n, options=a, shares=shares, data=name), f"{S}/v6/n/{out}.joblib"); np.savez(f"{S}/v6/n/{out}.npz", **z); print("finished", out, flush=True)
def per_picture(kind, z, tables):
    """{set: pictures x versions} mean log odds"""
    return {n: z[n].reshape(len(d), -1, 5).mean(2) if kind == "patch" else z[n].reshape(len(d), -1) for n, d in tables.items()}
def ranking(Z, tables):
    import ev
    main = ("dev", "final", "final5"); K = [0, 1, 3, 8, 10]; photo = lambda d: ((d.y == 0) & ~d.group.isin(["graphics"])).to_numpy(); sel = lambda f: np.concatenate([Z[n][f(tables[n])] for n in main])
    ai, ph = sel(lambda d: (d.y == 1).to_numpy()), sel(photo); red = sel(lambda d: ((d.y == 1) & d.group.eq("of_reddit")).to_numpy()); made = np.concatenate([Z[n][((d.y == 0) & (d.group.eq("graphics") | (n == "choose_check"))).to_numpy()] for n, d in tables.items()]); still = Z["vchoose_check"][(tables["vchoose_check"].y == 0).to_numpy()]
    def auc(a, b, cs): return round(100 * np.mean([roc_auc_score(np.r_[np.ones(np.isfinite(a[:, c]).sum()), np.zeros(np.isfinite(b[:, c]).sum())], np.r_[a[:, c][np.isfinite(a[:, c])], b[:, c][np.isfinite(b[:, c])]]) for c in cs]), 2)
    lim = np.quantile(ph[:, 0], .945); return {"photos/AI as is": auc(ai, ph, [0]), "5 versions": auc(ai, ph, K), "all versions": auc(ai, ph, range(ev.OLD)), "photos/Reddit AI": auc(red, ph, K), "made by people/AI": auc(ai, made, K), "real stills/AI": auc(ai, still, K), "AI found at 94.5% photos": round(100 * (ai[:, 0] > lim).mean(), 1), "..5 versions": round(100 * np.nanmean((ai[:, K] > lim)[np.isfinite(ai[:, K])]), 1), "made kept": round(100 * (made[:, K] <= lim)[np.isfinite(made[:, K])].mean(), 1), "stills kept": round(100 * (still[:, K] <= lim)[np.isfinite(still[:, K])].mean(), 1)}
if __name__ == "__main__":
    what, name, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    if what == "prep": prep(name, [a if "/" in a else f"{S}/v6/t/{a}" for a in rest if "=" not in a], [x for a in rest if a.startswith("without=") for x in a[8:].split(";")])
    elif what == "fit": fit(name, rest[0], dict(a.split("=", 1) for a in rest[1:]))
    else:
        import ev; tables = {n: d for n, d, x in ev.sets()}; load = lambda o: (joblib.load(f"{S}/v6/n/{o}.joblib"), np.load(f"{S}/v6/n/{o}.npz"))
        if what == "show":
            T = {}
            for o in rest:
                z = [load(q) for q in o.split("+")]; T[o] = ranking({n: np.mean([per_picture(m["kind"], s, tables)[n] for m, s in z], 0) for n in tables}, tables)
            print(pd.DataFrame(T).T.to_string())
        else:
            D = Path("/dev/shm/lab") / name; info = joblib.load(D / "info.joblib"); m, V, C = {}, [], []; shares = {}
            for a in rest[1:]:
                k, v = a.split("=")
                if k in ("real", "ai"): shares[k == "ai"] = dict(zip(("picture", "still", "graphic"), map(float, v.split(",")))); continue
                z = [load(o) for o in v.split(",")]; assert all(q["kind"] == k for q, _ in z); m[k] = Pipeline([*info[k], ("network", net.together([q["network"] for q, _ in z]) if len(z) > 1 else z[0][0]["network"])]); s = np.mean([q["vote"] for _, q in z], 0); V.append(s.reshape(-1, 5).mean(1) if k == "patch" else s); C.append({n: np.mean([per_picture(k, q, tables)[n] for _, q in z], 0) for n in tables}); shares = shares or z[0][0]["shares"]
            y, w = weights(info, "vote", shares); V = np.stack(V, 1); m["vote"] = LogisticRegression(C=1000).fit(V, y, w / w.mean()); f = f"{S}/v6/m/{rest[0]}.joblib"; joblib.dump(m, f, compress=3); P = {}
            for n in tables: q = np.stack([c[n] for c in C], -1); p = np.full(q.shape[:2], np.nan, np.float32); ok = np.isfinite(q).all(-1); p[ok] = m["vote"].predict_proba(q[ok])[:, 1]; P[n] = p
            np.savez(f"{S}/v6/scores_{rest[0]}.npz", **P); print(rest[0], "vote", m["vote"].coef_.round(3).tolist(), m["vote"].intercept_.round(3).tolist(), "shares", shares, os.path.getsize(f) // 1000, "kB")
