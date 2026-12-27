import sys, warnings, collections, time; warnings.filterwarnings("ignore"); sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from huggingface_hub import HfApi; from grab import *; from concurrent.futures import ThreadPoolExecutor
L = [d for d in HfApi(token=False).list_datasets(author="Rapidata", limit=200)]; N = [d.id for d in L if "t2i" in d.id.lower() or "image" in d.id.lower() or "flux" in d.id.lower() or "coherence" in d.id.lower() or "style" in d.id.lower()]; print(len(L), "sets;", [d.id.split("/")[1] for d in L if d.id not in N][:60])
def one(r):
    try:
        d = listing(r); p = [f[0] for f in d["files"] if f[0].endswith(".parquet")]; q = pq.ParquetFile(WebFile(url(r, d["rev"], p[-1]), 2**19)); C = [c for c in q.schema_arrow.names if "model" in c.lower() and "etail" not in c]; c = collections.Counter()
        for g in range(0, q.metadata.num_row_groups, max(1, q.metadata.num_row_groups // 4)):
            t = q.read_row_group(g, columns=C).to_pydict()
            for k in C: c.update(str(x) for x in t[k])
        return r.split("/")[1], d["licence"], len(p), round(sum(f[1] or 0 for f in d["files"]) / 1e9, 1), q.metadata.num_rows * len(p), q.metadata.num_row_groups, dict(c.most_common(30))
    except Exception as e: return r, repr(e)[:100]
with ThreadPoolExecutor(5) as ex:
    for o in ex.map(one, N): print(*o, flush=True)
