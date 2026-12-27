"""Names of the AI tools in OpenFake's validation, test and Reddit parts, with the row group (no pictures are read)."""
import sys, collections, time; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from grab import *; import pandas as pd; from concurrent.futures import ThreadPoolExecutor
R = "ComplexDataLab/OpenFake"; d = listing(R); p = [f[0] for f in d["files"] if f[0].startswith(("core/validation", "core/test", "reddit/", "supplement/reddit")) and f[0].endswith(".parquet")]; t0 = time.time()
def one(x):
    try:
        q = pq.ParquetFile(WebFile(url(R, d["rev"], x), 2**16)); C = [c for c in q.schema_arrow.names if c in ("label", "model", "type", "release_date", "source", "subreddit", "created_utc")]; o = [q.read_row_group(g, columns=C).to_pandas().assign(part=x, group=g) for g in range(q.metadata.num_row_groups)]; print(x, q.metadata.num_row_groups, sum(map(len, o)), q.schema_arrow.names, round(time.time() - t0), flush=True); return pd.concat(o)
    except Exception as e: print(x, repr(e)[:120], flush=True)
with ThreadPoolExecutor(6) as ex: t = pd.concat([x for x in ex.map(one, p) if x is not None], ignore_index=True)
t.to_pickle("/tmp/claude-0/s/794284144744/scratchpad/v6/of_models.pkl"); print("done", len(t))
