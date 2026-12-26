"""Send images through the demo's own service, exactly like uploads, and save its answers.

    python check.py PROFILE OUTPUT.csv FOLDER...

PROFILE is a profile of ``scripts/run_demo.py``, for example ``r2_blocks``. Each FOLDER holds
images and an ``index.csv`` with the columns ``file`` and ``label`` ("real" or anything else for AI).
Saved are the answer and its score, the score of the picture alone, and the note that was found in
the file: "ai_mark", "camera" or nothing.
"""

from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
service = None


def start_service(profile):
    """Build the same service as the demo command, once per process."""
    global service
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    spec = importlib.util.spec_from_file_location("run_demo", ROOT / "scripts/run_demo.py")
    run_demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_demo)
    from app.backend import demo

    demo_only = profile in getattr(run_demo, "DEMO_ONLY_PROFILES", {})
    kind = demo.DemoOnlyService if demo_only else demo.DevelopmentDemoService
    service = kind(ROOT, run_demo.demo_settings(profile))
    if not service.health()["ready"]:
        raise RuntimeError(f"The model of {profile} is not available")


def answer(path):
    try:
        result = service.analyze(Path(path).read_bytes())
    except ValueError as error:  # too small, damaged or not supported
        return "", None, None, "", str(error)
    notes = [name for name, note in result.get("file_notes", {}).items() if note]
    picture = result.get("picture_probability", result["ai_probability"])
    return result["label"], result["ai_probability"], picture, " ".join(notes), ""


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    profile, output, folders = sys.argv[1], sys.argv[2], sys.argv[3:]
    tables = [pd.read_csv(Path(name) / "index.csv").assign(group=Path(name).name, folder=name) for name in folders]
    images = pd.concat(tables, ignore_index=True)
    paths = [str(Path(folder) / file) for folder, file in zip(images["folder"], images["file"])]
    with ProcessPoolExecutor(initializer=start_service, initargs=(profile,)) as pool:
        columns = ["answer", "score", "picture_score", "note", "problem"]
        images[columns] = list(pool.map(answer, paths, chunksize=4))
    images.drop(columns="folder").to_csv(output, index=False)
    images = images[images["answer"] != ""]
    images["right"] = (images["answer"] == "AI-generated") == (images["label"] != "real")
    images["class"] = images["label"].where(images["label"] == "real", "AI")
    print(images.groupby(["group", "class"])["right"].agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    main()
