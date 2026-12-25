"""Is any outside image a near-copy of a training or validation image? Project rule: perceptual hashes at most 4 bits apart. Reads recorded hashes of train/val rows; opens no dataset image."""
import json; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
import imagehash, numpy as np, pandas as pd
from PIL import Image, ImageOps
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); D = S / "drive/r2/data"
bits = lambda h: np.array([int(c) for c in bin(int(h, 16))[2:].zfill(64)], dtype=np.uint8)


def one(p):
    with Image.open(p) as im:
        im.draft("RGB", (1024, 1024)) if "hdrplus" in str(p) else None  # a hash needs no full-size decoding
        return p.parent.name, p.name, str(imagehash.phash(ImageOps.exif_transpose(im), hash_size=8))


if __name__ == "__main__":
    m = pd.read_csv(D / "audit/active_manifest.csv", usecols=["id", "label", "original_phash"], dtype={"original_phash": str}).merge(pd.read_csv(D / "splits.csv")[["id", "split"]], on="id"); m = m[m.split.isin(["train", "val"])].reset_index(drop=True)
    seen = pd.read_csv(S / "final2/fresh.csv"); files = [S / "ds/fresh" / s / f for s, f in zip(seen.source, seen.file)] + sorted((S / "ds/phone/hdrplus").glob("*.jpg"))
    with ProcessPoolExecutor(1) as pool: rows = list(pool.map(one, files, chunksize=16))
    A, B = np.stack([bits(h) for *_, h in rows]), np.stack([bits(h) for h in m.original_phash]); far = (A[:, None, :] != B[None, :, :]).sum(-1); near = far.min(1); flat = np.array([bits(h).sum() in (0, 64) for *_, h in rows])
    print(len(rows), "outside images against", len(m), "dataset images; closest distance per image:", {int(k): int(v) for k, v in zip(*np.unique(near, return_counts=True))})
    for i in np.flatnonzero(near <= 6): j = far[i].argmin(); print("close:", rows[i][:2], "to", m.id[j], "label", m.label[j], m.split[j], "distance", int(near[i]))
    json.dump({"outside_images": len(rows), "dataset_images": len(m), "closest_distance": int(near.min()), "within_4_bits": int((near <= 4).sum())}, open(S / "final2/near_copies.json", "w"))
