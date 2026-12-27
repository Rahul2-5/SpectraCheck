import sys; sys.path[:0] = ["/home/user/SpectraCheck", "/home/user/SpectraCheck/src"]; import warnings; warnings.filterwarnings("ignore"); import pandas as pd; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor; from app.backend.file_notes import read_file_notes
S = "/tmp/claude-0/s/794284144744/scratchpad"
def one(f):
    try: n = read_file_notes(Path(f).read_bytes()); return n["ai_mark"] or "", n["camera"] or ""
    except Exception as e: return "", ""
if __name__ == "__main__":
    t = pd.read_csv(S + "/v4/meta.csv", keep_default_na=False)[["file", "y", "model"]]; g = pd.concat([pd.read_csv(f"{S}/v4/idx/g_{u}/index.csv", keep_default_na=False) for u in ("train", "choose")]).assign(y=0)[["file", "y", "model"]]; g["g"] = 1; t = pd.concat([t.assign(g=0), g]); ok = t.file.map(lambda f: Path(f).exists()); print("missing", int((~ok).sum())); t = t[ok]
    with ProcessPoolExecutor(2) as ex: t["mark"], t["camera"] = zip(*ex.map(one, t.file, chunksize=64))
    t.to_csv(S + "/v4/notes5.csv", index=False); print(t.groupby(["y", "g"]).agg(files=("y", "size"), mark=("mark", lambda x: (x != "").sum()), camera=("camera", lambda x: (x != "").sum())).to_string()); print(t[(t.y == 0) & (t.mark != "")].to_string()[:1500])
