"""usage: mean.py NAME MODEL MODEL ...   Scores of several networks together (mean log odds), from the saved scores of weak.py; writes scores_NAME.npz."""
import sys; import numpy as np; S = "/tmp/claude-0/s/794284144744/scratchpad/v6/scores_"; Z = [np.load(S + n + ".npz") for n in sys.argv[2:]]; f = lambda p: np.log(np.clip(p, 1e-9, None) / np.clip(1 - p, 1e-9, None))
np.savez(S + sys.argv[1] + ".npz", **{k: 1 / (1 + np.exp(-np.mean([f(z[k]) for z in Z], 0))) for k in Z[0].files}); print("written", sys.argv[1])
