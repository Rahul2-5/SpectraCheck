"""usage: more.py MODEL ...   Other tests on images for choosing: moved patches, very small copies, the user's two AI pictures, charts and drawings made by people (the reviewer's test)."""
import os, sys, io, glob
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "2")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6/scripts", S + "/v6"]; import numpy as np, joblib, train, recipe; from PIL import Image
prob = lambda m, X: m["vote"].predict_proba(train.scores(m, X).reshape(-1, 2))[:, 1].reshape(X.shape[:2]); feats = lambda im: recipe.features(recipe.patches(im, recipe.size_factor(im, 1600), None)).reshape(5, -1)
c = S + "/v6/more.npz"
if not os.path.exists(c):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import ImageDraw, ImageFont; r = np.random.default_rng(9); out = []; I = "/tmp/claude-0/-home-user-SpectraCheck/e68ad149-01c0-5ec9-87c5-f3ae8c424b84/images/"
    user = [feats(recipe.load(I + f)) for f in ("4.webp", "6.webp")]; styles = ["default", "ggplot", "dark_background", "seaborn-v0_8", "bmh", "fivethirtyeight"]; rgb = lambda b: Image.open(io.BytesIO(b)).convert("RGB")
    for i in range(24):
        with plt.style.context(styles[i % 6]):
            fig, ax = plt.subplots(figsize=(10.24, [10.24, 6.4, 7.68][i % 3]), dpi=100); t = i % 4
            if t == 0: ax.plot(np.cumsum(r.normal(size=60)), lw=3); ax.plot(np.cumsum(r.normal(size=60)), lw=3)
            if t == 1: ax.barh([f"Item {j}" for j in range(9)], np.sort(r.random(9)))
            if t == 2: ax.scatter(*r.normal(size=(2, 300)), c=r.random(300), s=60)
            if t == 3: ax.pie(r.random(5), labels=list("ABCDE"))
            ax.set_title(f"Yearly results by group, part {i}", fontsize=20); s = io.BytesIO(); fig.savefig(s); plt.close(fig); out.append(feats(rgb(s.getvalue())))
    font = lambda n: ImageFont.truetype(glob.glob(S + "/venv/lib/python3*/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf")[0], n)
    for i in range(20):
        im = Image.new("RGB", (1024, [1024, 768][i % 2]), tuple(int(v) for v in r.integers(0, 256, 3))); d = ImageDraw.Draw(im)
        for _ in range(int(r.integers(3, 14))):
            x, y = r.integers(0, 900, 2); w, h = r.integers(60, 400, 2); q = tuple(int(v) for v in r.integers(0, 256, 3)); (d.ellipse if r.random() < .5 else d.rectangle)((int(x), int(y), int(x + w), int(y + h)), fill=q)
        d.text((90, 300), ["DAY OFF", "OPEN", "STABILITY", "Hello you", "SALE"][i % 5], font=font(int(r.integers(80, 170))), fill="white"); out.append(feats(im))
    for f in sorted(glob.glob(S + "/shots/*.png") + glob.glob(S + "/shots_final/*.png") + glob.glob(S + "/uishots/*.png")): im = recipe.load(f); out += [feats(im)] if min(im.size) >= 256 else []
    np.savez(c, user=np.stack(user), graphics=np.stack(out))
z, sh, sm = np.load(c), np.load(S + "/v4/f/shift.npz"), np.load(S + "/v4/f/small.npz")
for f in sys.argv[1:]:
    m = joblib.load(f); n = os.path.basename(f)[:-7]; X, y = sh["X"], sh["y"]; p = prob(m, X) > .5; a, r = 100 * p[y].mean(0), 100 * (~p[~y]).mean(0); print(f"{n:10} moved patches: " + " ".join(f"{h} {a[2*i]:.0f}/{r[2*i]:.0f} -> {a[2*i+1]:.0f}/{r[2*i+1]:.0f} ({(a[2*i+1]+r[2*i+1]-a[2*i]-r[2*i])/2:+.1f})" for i, h in enumerate(("asis", "jpeg85", "webp80"))))
    X, y = sm["X"], sm["y"]; o = []
    for i, s in enumerate((1024, 768, 512, 384)): k = np.isfinite(X[:, i, 0, 0]); p = prob(m, X[k, i:i + 1])[:, 0]; o.append(f"{s}px {100*(p[y[k]]>.5).mean():.0f}/{100*(p[~y[k]]<=.5).mean():.0f}")
    print(" " * 10, "small copies AI/real:", " | ".join(o)); g = prob(m, z["graphics"][:, None])[:, 0]; print(" " * 10, "user's pictures (cat, man):", prob(m, z["user"][:, None])[:, 0].round(3), "| charts, drawings called AI:", int((g[:44] > .5).sum()), "of 44, over 80%:", int((g[:44] > .8).sum()), "| page screenshots called AI:", int((g[44:] > .5).sum()), "of", len(g) - 44)
