"""usage: gs_meta.py REPO OUT.csv PER_WEEK   Read the small tables (no pictures) of some shards of every week."""
import sys, io, time, random, warnings; warnings.filterwarnings("ignore"); from concurrent.futures import ThreadPoolExecutor; import httpx, pandas as pd; from huggingface_hub import HfApi
r, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); i = HfApi(token=False).dataset_info(r); fs = [f.rfilename for f in i.siblings]; W = {}
for f in fs:
    if f.endswith(".parquet"): W.setdefault(f.split("/")[0], []).append(f)
random.seed(5); pick = [f for w in sorted(W) for f in random.sample(W[w], min(n, len(W[w])))]; s = httpx.Client(follow_redirects=True)
def one(f):
    for k in range(5):
        try:
            q = s.get(f"https://huggingface.co/datasets/{r}/resolve/{i.sha}/{f}", timeout=30)
            if q.status_code == 429: time.sleep(20 * (k + 1)); continue
            q.raise_for_status(); t = pd.read_parquet(io.BytesIO(q.content)); t = t.drop(columns=[c for c in ("prompt_content", "validator_hotkey", "generator_hotkey") if c in t]); return t.assign(shard=f, prompt=pd.read_parquet(io.BytesIO(q.content), columns=["prompt_content"]).prompt_content.str[:60] if "prompt_content" in pd.read_parquet(io.BytesIO(q.content)).columns else "")
        except Exception as e: err = repr(e)[:80]; time.sleep(2)
    return None
with ThreadPoolExecutor(6) as ex: t = [x for x in ex.map(one, pick) if x is not None]
t = pd.concat(t, ignore_index=True); t["rev"] = i.sha; t.to_csv(out, index=False); print(r, len(pick), "shards read", len(t), "rows", t.model_name.nunique(), "names", len([f for f in fs if f.startswith("archives")]), "archives")
