"""usage: fit.py NAME [patch=256,64,0.01,12] [image=256,64,0.1,16] PREFIX ...    Train one candidate with the study's own script; settings can be changed for a comparison."""
import os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(k, "2")
S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v4/scripts"); import train; t = time.time(); name, rest = sys.argv[1], sys.argv[2:]
for x in [a for a in rest if "=" in a]:
    k, v = x.split("="); *l, a, e = v.split(","); train.NETWORKS[k] = {"layers": tuple(map(int, l)), "alpha": float(a), "epochs": int(e)}
sys.argv = ["train.py", f"{S}/v4/m/{name}.joblib", *[a for a in rest if "=" not in a]]; os.makedirs(S + "/v4/m", exist_ok=True); print(name, train.NETWORKS, flush=True); train.main(); print("seconds", round(time.time() - t))
