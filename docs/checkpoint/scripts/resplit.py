"""Recreate the R2 active manifest and frozen split with the project's functions; compare recorded hashes."""
import sys, hashlib, json
from io import BytesIO
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, imagehash
from PIL import Image
from aidetect.audit import audit_table, duplicate_groups, estimate_jpeg_quality
from aidetect.io_utils import load_config, config_hash
from aidetect.preprocess import _canonical_patch
from aidetect.splits import balance_classes, make_group_splits

D = Path(sys.argv[1]); SRC = D / "r2src" / "main"; CFG = load_config("/home/user/SpectraCheck/config_r2.yaml")


def describe(chunk): return audit_table(chunk, SRC, phash_size=CFG["audit"]["phash_size"])


def treat(rows):
    out = []
    for row in rows:
        patch = _canonical_patch(SRC / row["rel_path"], CFG)
        with Image.open(BytesIO(patch)) as image:
            quality, residual = estimate_jpeg_quality(image.quantization)
            out.append({**row, "rel_path": "main/" + row["rel_path"],
                "source_width": row["width"], "source_height": row["height"], "source_n_bytes": row["n_bytes"],
                "source_format": row["format"], "source_sha256": row["sha256"], "original_sha256": row["sha256"],
                "canonical_sha256": sha256(patch).hexdigest(), "original_phash": row["phash"],
                "phash": str(imagehash.phash(image, hash_size=CFG["audit"]["phash_size"])),
                "width": image.width, "height": image.height, "aspect_ratio": 1., "format": "JPEG", "mode": "RGB",
                "is_jpeg": 1, "n_bytes": len(patch), "jpeg_quality": quality, "jpeg_quality_table_mae": residual,
                "config_hash": config_hash(CFG), "metadata_domain": "treated_input", "source_config_hash": row["config_hash"]})
    return out


if __name__ == "__main__":
    manifest = pd.read_csv(SRC / "manifest.csv", dtype={"id": str})
    with ProcessPoolExecutor(4) as pool:
        original = pd.concat(pool.map(describe, [manifest.iloc[k:k+250] for k in range(0, len(manifest), 250)]), ignore_index=True)
        eligible = original[["width", "height"]].min(axis=1) >= CFG["image_size"]
        before = balance_classes(original[eligible], CFG["seed"])
        recs = before.to_dict("records")
        active = pd.DataFrame([r for part in pool.map(treat, [recs[k:k+200] for k in range(0, len(recs), 200)]) for r in part])
    active["group_id"] = duplicate_groups(active, CFG["audit"]["duplicate_hamming_distance"])
    original.to_csv(D / "original_audit.csv", index=False)
    active.to_csv(D / "active_manifest.csv", index=False)
    got = hashlib.sha256((D / "active_manifest.csv").read_bytes()).hexdigest()
    print("eligible", int(eligible.sum()), "balanced", len(before))
    print("active manifest matches the record:", got == "2af4d01ee69adadc0f28c741ad2bafed846d73c958b0f114efca939122ee05e8", got[:16])
    s = CFG["splitting"]
    splits = make_group_splits(active, CFG["split"], CFG["seed"], tolerance=s["proportion_tolerance"], time_limit=s["solver_time_limit_seconds"])
    payload = splits.to_csv(index=False, lineterminator="\n").encode()
    print("split matches the record:", hashlib.sha256(payload).hexdigest() == "1e823b5df253951bc2a7221b618fc7c0e5716f85066d509a3d9442c56ccfef93")
    (D / "splits.csv").write_bytes(payload)
    print(splits.groupby(["split", "label"]).size().to_dict())
