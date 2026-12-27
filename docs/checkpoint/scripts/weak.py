"""usage: weak.py MODEL ...   Scoreboard of the weak points, on images for choosing only (never the final sample). Share right in percent."""
import sys, os; S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path[:0] = [S + "/v6", S + "/v4"]; import numpy as np, pandas as pd, joblib, ev
from pathlib import Path
DRAWN = r"\b(?:logo|poster|sign|label|illustration|cartoon|anime|manga|painting|painted|drawing|drawn|comic|icon|sticker|sketch|vector|watercolou?r|infographic|diagram|chart|typography|flat|pixel art|cover|storybook|graffiti|mural)\b"
V = {v: i for i, v in enumerate(ev.N)}; NOT_LEARNED = ("illustrious", "midjourney-7", "veo-3", "wan-video-2.5", "sora-2", "recraft-v3", "halfmoon", "ernie-image-turbo", "recraft-v2", "aurora", "frames", "lumina")
def board(P, D):
    """P: scores per set (pictures x versions), D: tables per set. Returns {line: share right}"""
    o, info = {}, {}
    def share(sel, versions, ai):
        z = [P[n][np.ix_(np.flatnonzero(s(D[n]).to_numpy()), [V[v] for v in versions])] for n, s in sel.items() if n in P]; z = np.concatenate(z) if z else np.empty((0, 1)); z = z[np.isfinite(z)]; return round(100 * ((z > .5) == ai).mean(), 1) if len(z) else np.nan
    main = ("dev", "final", "final5"); K = ["asis", "jpeg90", "webp80", "web", "posted"]; one = lambda f, sets=main: {n: f for n in sets}
    photo = lambda d: (d.y == 0) & ~d.group.isin(["graphics"]); ai = lambda d: d.y == 1; logo = lambda d: (d.y == 0) & d.model.str.contains("logo")
    o["logos kept"] = share({**one(logo, ("g_dev", "final5", "choose_check"))}, K, 0); o["covers kept"] = share(one(lambda d: d.model.str.contains("cover"), ("final5", "choose_check")), K, 0)
    o["other made kept"] = share(one(lambda d: (d.y == 0) & (d.group.isin(["graphics"]) | d.group.eq(d.model)) & ~d.model.str.contains("logo|cover|YouTube"), ("g_dev", "final5")), K, 0)
    r = lambda d: d.group.eq("of_reddit") & (d.y == 1); o["reddit AI found"] = share(one(r), K, 1); o["reddit photos kept"] = share(one(lambda d: d.group.eq("of_reddit") & (d.y == 0)), K, 0); o["real video stills kept"] = share(one(lambda d: d.y == 0, ("vchoose_check",)), K, 0)
    o["web copies: photos kept"] = share(one(photo), ["web", "posted"], 0); o["web copies: AI found"] = share(one(ai), ["web", "posted"], 1)
    o["not learned AI found"] = share(one(lambda d: (d.y == 1) & d.model.str.contains("|".join(NOT_LEARNED))), K, 1)
    info["(AI drawings, logos, posters found)"] = share(one(lambda d: (d.y == 1) & (d.prompt if "prompt" in d else d.model).astype(str).str.lower().str.contains(DRAWN, regex=True) & (("prompt" in d) and d.prompt.ne(""))), K, 1)
    for g in ("flickr30k", "unsplash", "vizwiz", "of_test"): info[f"({g} photos kept)"] = share(one(lambda d, g=g: d.group.eq(g) & (d.y == 0)), K, 0)
    o["photos kept, as is"] = share(one(photo), ["asis"], 0); o["AI found, as is"] = share(one(ai), ["asis"], 1); o["photos kept, all"] = share(one(photo), ev.N[:ev.OLD], 0); o["AI found, all"] = share(one(ai), ev.N[:ev.OLD], 1)
    made = lambda d: (d.y == 0) & (d.group.isin(["graphics"]) | d.group.eq(d.model)) & ~d.model.str.contains("YouTube")
    for v in ev.N[ev.OLD:]: info[f"({v}: AI found)"] = share(one(ai), [v], 1); info[f"({v}: photos kept)"] = share(one(photo), [v], 0); info[f"({v}: made by people kept)"] = share(one(made, ("g_dev", "final5", "choose_check")), [v], 0)
    return o, info
if __name__ == "__main__":
    D = {}; T = {}; E = {}
    for n, d, x in ev.sets(): d.attrs["shape"] = x.shape[:2]; D[n] = d
    for f in sys.argv[1:]:
        c = Path(S + "/v6/scores_" + Path(f).stem + ".npz"); P = dict(np.load(c)) if c.exists() and (not Path(f).exists() or c.stat().st_mtime > Path(f).stat().st_mtime) else {}
        if set(P) != set(D) or any(P[n].shape != D[n].attrs["shape"] for n in D):
            m = joblib.load(f)
            for n, d, x in ev.sets():
                if n not in P or P[n].shape != x.shape[:2]: P[n] = ev.prob(m, x)
            np.savez(c, **P)
        T[Path(f).stem], E[Path(f).stem] = board(P, D)
    t = pd.DataFrame(T); t.loc["AVERAGE of all lines"] = t.mean().round(1); t = pd.concat([t, pd.DataFrame(E)]); t["n pictures"] = ""; print(t.drop(columns="n pictures").to_string())
