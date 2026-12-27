"""File lists of public datasets, fetched once and kept. usage: listing.py REPO ..."""
import json, sys, time, warnings, os; warnings.filterwarnings("ignore"); from pathlib import Path; H = Path("/tmp/claude-0/s/794284144744/scratchpad/v6/lists"); H.mkdir(exist_ok=True)
def listing(repo):
    f = H / (repo.replace("/", "__") + ".json")
    if f.exists(): return json.loads(f.read_text())
    from huggingface_hub import HfApi
    for k in range(25):
        try:
            i = HfApi(token=False).dataset_info(repo, files_metadata=True); d = {"repo": repo, "rev": i.sha, "licence": (i.card_data or {}).get("license") if i.card_data else None, "files": [[x.rfilename, x.size] for x in i.siblings]}; f.write_text(json.dumps(d)); return d
        except Exception as e:
            if "429" not in repr(e): raise
            time.sleep(45)
    raise OSError("limit")
if __name__ == "__main__":
    for r in sys.argv[1:]:
        try: d = listing(r); print(r, d["rev"][:10], len(d["files"]), "files", round(sum(x[1] or 0 for x in d["files"]) / 1e9, 1), "GB", d["licence"], flush=True)
        except Exception as e: print(r, "ERROR", repr(e)[:120], flush=True)
        time.sleep(2)
