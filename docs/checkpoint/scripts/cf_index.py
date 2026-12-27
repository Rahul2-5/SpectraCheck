"""Tables of the evaluation part of Community Forensics: tool, source and size of every row group (no pictures)."""
import sys, time, threading; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from grab import *; import pandas as pd; from concurrent.futures import ThreadPoolExecutor
R = "OwensLab/CommunityForensics-Eval"; d = listing(R); p = sorted(f[0] for f in d["files"] if f[0].endswith(".parquet")); t0 = time.time(); out = []
def one(x):
    try:
        q = pq.ParquetFile(WebFile(url(R, d["rev"], x), 2**17)); C = ["image_name", "format", "resolution", "model_name", "real_source", "label", "nsfw_flag", "architecture"]
        for g in range(q.metadata.num_row_groups): t = q.read_row_group(g, columns=C).to_pandas(); t["resolution"] = t.resolution.map(lambda v: "x".join(map(str, v))); out.append(t.assign(part=x, group=g, row=range(len(t)), size=sum(q.metadata.row_group(g).column(c).total_compressed_size for c in range(q.metadata.num_columns))))
    except Exception as e: print(x, repr(e)[:100], flush=True)
with ThreadPoolExecutor(8) as ex:
    for i, _ in enumerate(ex.map(one, p[::2]), 1):
        if i % 25 == 0: print(i, len(out), round(time.time() - t0), "s", flush=True); pd.concat(out, ignore_index=True).to_pickle("/tmp/claude-0/s/794284144744/scratchpad/v6/cf_eval.pkl")
t = pd.concat(out, ignore_index=True); t.to_pickle("/tmp/claude-0/s/794284144744/scratchpad/v6/cf_eval.pkl"); print("done", len(t), t[t.label == 1].model_name.value_counts().to_dict(), t[t.label == 0].real_source.value_counts().to_dict())
