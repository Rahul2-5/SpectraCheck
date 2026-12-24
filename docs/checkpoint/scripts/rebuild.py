"""Rebuild the project's original-image collection from verified shards with the project's own functions."""
import sys, random, glob, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq
from aidetect.data import _save_original, _prepare_output, _finish_output, reservoir_sample

D = Path(sys.argv[1]); OUT = D / "r2src" / "main"
DIGEST = "ce79d3ef5f012768bbc377db9cdd9226377a1449a13a7725d9d49189f3549dce"   # config.yaml hash recorded at acquisition
GEN = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
SPEC = {"kind": "main", "repo_id": "TheKernel01/Tiny-GenImage", "revision": "89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69",
        "generator_name": "SD15", "source_splits": ["train", "validation"], "max_real": 4000, "seed": 42, "config_hash": DIGEST}


def save_shard(task):
    path, split, base, want = task
    f, rows, at = pq.ParquetFile(path), [], base
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        need = [i for i in range(n) if at + i in want]
        if need:
            t = f.read_row_group(g, columns=["image", "label", "generator"]).take(need).to_pylist()
            for i, r in zip(need, t):
                rows.append(_save_original(OUT, f"{split}_{at+i}", r["label"], GEN[r["generator"]], split, r["image"]["bytes"], DIGEST))
        at += n
    return rows


if __name__ == "__main__":
    shards, refs, counts, targets = [], [], dict.fromkeys(GEN, 0), set()
    for split in ("train", "validation"):
        base = 0
        for p in sorted(glob.glob(str(D / "parquet" / f"{split}-*.parquet"))):
            t = pq.read_table(p, columns=["label", "generator"]).to_pydict()
            for i, (l, g) in enumerate(zip(t["label"], t["generator"])):
                counts[GEN[g]] += 1
                assert (l == 0) == (g == 0)
                if g == 6: targets.add((split, base + i))
                elif l == 0: refs.append((split, base + i))
            shards.append((p, split, base)); base += len(t["label"])
    chosen = targets | set(reservoir_sample(iter(refs), 4000, random.Random(42)))
    OUT.parent.mkdir(parents=True, exist_ok=True); _prepare_output(OUT, SPEC)
    tasks = [(p, s, b, {i for sp, i in chosen if sp == s}) for p, s, b in shards]
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(save_shard, tasks) for r in part]
    schema = {"labels": ["real", "fake"], "generators": GEN, "target_id": 6, "real_id": 0}
    r = _finish_output(OUT, rows, SPEC, counts, {"train": schema, "validation": schema})
    print("manifest", r["manifest_sha256"], "matches the record:", r["manifest_sha256"] == "61270a3c51cc70a8059407c1a705549b363f9c5ef11ec497685d94b853c0be61")
