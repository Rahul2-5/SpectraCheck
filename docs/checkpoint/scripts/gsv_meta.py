import sys, io, random; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from grab import *; import pandas as pd; from concurrent.futures import ThreadPoolExecutor
R="gasstation/gs-videos-v4"; d=listing(R); f=[x[0] for x in d["files"] if x[0].startswith("data_") and x[0].endswith(".parquet")]; random.seed(6); P=[p for w in ("2026W43","2026W42","2026W41","2026W40","2026W38","2026W36") for p in random.sample([x for x in f if w in x], 25)]
def one(p):
    try: t=pd.read_parquet(io.BytesIO(file_bytes(R,d["rev"],p))); return t.assign(shard=p)
    except Exception as e: return None
with ThreadPoolExecutor(8) as ex: t=pd.concat([x for x in ex.map(one,P) if x is not None],ignore_index=True)
print(t.dtypes.to_string()); print(len(t)); t["week"]=t.shard.str[5:12]; t.to_pickle("/tmp/claude-0/s/794284144744/scratchpad/v6/gsv.pkl"); print(t.groupby("week").model_name.value_counts().to_string()); print(t.iloc[0].astype(str).str[:300].to_string())
