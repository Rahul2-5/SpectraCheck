"""usage: install6.py CHECKOUT MODEL.joblib LIST.csv.gz LIMITS.txt   Put the chosen model, its record and the list of its training pictures into a checkout."""
import sys, json, shutil, platform; from pathlib import Path; import pandas as pd, joblib, numpy, sklearn, xgboost; from collections import Counter
S = "/tmp/claude-0/s/794284144744/scratchpad"; root = Path(sys.argv[1]).resolve(); sys.path[:0] = [str(root / "src"), str(root), S + "/v6", S + "/v4"]; from families import family; from aidetect.io_utils import config_hash, load_config, sha256_of_file
cfg = load_config(root / "config_newer_tools.yaml"); art = root / cfg["paths"]["artifacts_root"]; (art / "models").mkdir(parents=True, exist_ok=True); target = art / "models/frequency_model.joblib"; shutil.copyfile(sys.argv[2], target); shutil.copyfile(sys.argv[3], root / "docs/newer_tools_study/training_images.csv.gz")
d = pd.read_csv(sys.argv[3], keep_default_na=False); ai, real = d[d.label == "fake"], d[d.label == "real"]
NAMES = {"laion": "website images (LAION)", "LAION": "website images (LAION)", "pexels": "Pexels stock photos", "project photo": "ImageNet photos", "imagenet": "ImageNet photos", "openimages": "Open Images photos", "sun397": "SUN397 scene photos", "spaq": "SPAQ phone photos", "flickr": "Flickr photos (CommonCatalog)", "coco": "COCO photos", "docci": "DOCCI camera photos", "flickr2k": "Flickr2K photos", "food101": "Food-101 photos", "hdrplus": "HDR+ phone photos", "HDR+ phone photos": "HDR+ phone photos", "pets": "Oxford pet photos", "camera originals (RAISE)": "RAISE camera originals", "Mixkit videos": "stills from Mixkit videos", "YouTube videos (Video-MME)": "stills from YouTube videos", "Pexels videos": "stills from Pexels videos"}
def source(m, s):
    if s == "made_by_people": return "charts, screenshots and other pictures made by people"
    if s == "graphics": return "logos, covers, comics and other pictures made by people"
    if s == "reddit": return "stills from videos on Reddit" if "video still" in m else "photos from Reddit"
    return NAMES[m]
UNNAMED = {"AI pictures from Reddit (tool not named)", "AI logos (tool not named)", "AI cartoons (tool not named)", "Google image tool large"}  # learned from, but no tool that could be counted
def tool(m, s):
    if s == "reddit": return "AI pictures from Reddit (tool not named)"
    f = family(m); return {"illustrious": "Illustrious"}.get(f, f)
tools = Counter(tool(m, s) for m, s in zip(ai.model, ai.source)); kinds = Counter(source(m, s) for m, s in zip(real.model, real.source))
record = {"artifact_key": "frequency_networks", "config_sha256": config_hash(cfg), "model_sha256": sha256_of_file(target), "r0": 120, "k_mad": 5, "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__, "numpy": numpy.__version__, "joblib": joblib.__version__},
 "learned_from": {"ai_images": len(ai), "ai_tools": [k for k, _ in tools.most_common() if k not in UNNAMED], "real_photos": len(real), "photo_sources": [k for k, _ in kinds.most_common()]}, "limits": Path(sys.argv[4]).read_text().strip(), "large_image": None}
(art / "model_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8"); json.dump(sorted({family(m) for m, s in zip(ai.model, ai.source) if s != "reddit"}), open(S + "/v6/learned.json", "w"), indent=0)
print(len(ai), "AI pictures,", len([k for k in tools if k not in UNNAMED]), "named families,", sum(v for k, v in tools.items() if k in UNNAMED), "pictures without a named tool;", len(real), "real pictures,", len(kinds), "sources", record["model_sha256"]); print(tools.most_common()); print(kinds.most_common())
