"""Collect every number used in the docs from the result files. usage: build_values.py <limits.md> <tests.md> <out.json>"""
import hashlib, json, subprocess, sys
from datetime import datetime
from pathlib import Path
from aidetect.io_utils import config_hash, load_config
S, RUN, R = Path("/tmp/claude-0/s/794284144744/scratchpad"), Path("/content/ai-image-fft-detector"), Path("/home/user/SpectraCheck"); O, LOG = S / "final2", S / "official2"
new = json.loads((R / "reports/r2_blocks/phase_6_results.json").read_text()); old = json.loads((R / "reports/r2_fast_rf_t4/phase_6_results.json").read_text())
choice = json.loads((R / "artifacts/r2_blocks/feature_choice.json").read_text()); primary = json.loads((R / "artifacts/r2_blocks/primary_model.json").read_text()); versions = json.loads((R / "artifacts/r2_blocks/versions.json").read_text())
checks = json.loads((O / "final_checks.json").read_text()); pair = json.loads((O / "paired.json").read_text()); hashes = json.loads((R / "reports/r2_blocks/model_hashes.json").read_text())
N, O6 = {m["key"]: m for m in new["models"]}, {m["key"]: m for m in old["models"]}; key = primary["artifact_key"]; best = N[key]; C = best["validation_resaved"]
pct = lambda x: f"{100 * x:.2f}%"; one = lambda x: f"{100 * x:.1f}%"
assert key == "frequency_svm" and new["validation_rows"] == 750 and new["test_features_read"] is False and len(N) == 6
right = round(best["validation_accuracy"] * 750); assert abs(right / 750 - best["validation_accuracy"]) < 1e-12
LABEL = {"svm": "SVM", "rf": "Random Forest", "xgb": "XGBoost"}
rows = [f"| {m['feature_set'].capitalize()} {LABEL[m['model']]} | {100*m['cv_mean']:.2f}% ± {100*m['cv_sd']:.2f} | {pct(m['validation_accuracy'])} | {m['validation_roc_auc']:.4f} | {m['validation_brier_score']:.4f} | {pct(O6[k]['validation_accuracy'])} |" for k, m in N.items()]
def row(name, r): return f"| {name} | {pct((r['ai_found'] + r['real_kept']) / 2 if 'balanced' not in r else r['balanced'])} | {one(r['ai_found'])} | {one(r['real_kept'])} |"
assert abs(checks["app"]["accuracy"] - best["validation_accuracy"]) < 1e-12 and checks["app"]["ai_found"] == C["as_is"]["ai_found"]
history = [row("As they are", C["as_is"]), row("Saved once more like a real training photo", C["val_photo"]), row("Same file history", {"ai_found": C["val_photo"]["ai_found"], "real_kept": C["as_is"]["real_kept"]}), row("Saved like a website", C["val_web"]),
           *(row(t, checks[k]) for t, k in (("JPEG quality 85", "JPEG quality 85"), ("JPEG quality 75", "JPEG quality 75"), ("Saved twice: JPEG quality 90, then 80", "JPEG 90 then 80"), ("WebP quality 80", "WebP quality 80"), ("Made 25% smaller", "made 25% smaller"), ("Made 25% larger", "made 25% larger"), ("Cropped to 60-90% of each side, at a random place", "cropped"), ("Cropped the same way, then JPEG quality 85", "cropped, then JPEG 85")))]
outside = json.loads((O / "fresh.json").read_text()); assert outside.pop("skipped_too_small") is not None
NAME = {"coco": "COCO photos", "food101": "Food-101 photos", "pets": "Oxford-IIIT Pet photos", "flickr2k": "Flickr2K photos", "docci": "DOCCI camera photos", "diffusiondb": "DiffusionDB, Stable Diffusion images"}
phone = json.loads((O / "phone.json").read_text()); assert phone["photos"] == 150; kept = lambda n, how: 1 - phone[n][how]["called_ai"]
def share(r): return f"{one(r['share'])} ({100 * r['low']:.0f}-{100 * r['high']:.0f})"
outside_rows = [f"| {NAME[k]} | {o['images']} | {o['median_longer_side']} px | {one(o['right']['old as it is']['share'])} | {share(o['right']['new as it is'])} | {one(o['right']['new JPEG 85']['share'])} |" for k, o in outside.items()]
a = phone["new"]["as it is"]; phone_row = f"| HDR+ phone photos (Nexus, Pixel) | {phone['photos']} | {phone['median_longer_side']} px | {one(kept('old', 'as it is'))} | {one(kept('new', 'as it is'))} ({100 * (1 - a['high']):.0f}-{100 * (1 - a['low']):.0f}) | {one(kept('new', 'JPEG 85'))} |"
outside_rows.insert(list(outside).index("docci") + 1, phone_row)
import pandas as pd
each = pd.read_csv(O / "fresh.csv"); group = lambda s: each[each.source == s]; assert set(group("flickr2k").kind) == {"PNG"}
square = group("diffusiondb"); square = square[(square.width == 512) & (square.height == 512)]; large = group("docci"); assert (large["new as it is"] > .5).sum() == len(large) - outside["docci"]["right"]["new as it is"]["count"]
seen = pd.read_csv(O / "final_checks.csv"); assert len(seen) == 750 and int(((seen.app > .5) == (seen.label == 1)).sum()) == right
def bands(score, ai):
    sure, good = score.where(score > .5, 1 - score), (score > .5) == ai; parts = [sure > .95, (sure > .8) & (sure <= .95), sure <= .8]; assert sum(int(b.sum()) for b in parts) == len(score)
    return [f"{int(b.sum())} | {one(good[b].mean())}" for b in parts]
phones = pd.read_csv(O / "phone.csv"); assert len(phones) == 150 and int((phones["new as it is"] > .5).sum()) == round(150 * a["called_ai"])
others = pd.concat([pd.DataFrame({"score": each["new as it is"], "ai": each.source == "diffusiondb"}), pd.DataFrame({"score": phones["new as it is"], "ai": False})], ignore_index=True)
score_rows = [f"| {t} | {a} | {b} |" for t, a, b in zip(("Below 5% or above 95%", "5% to 20%, or 80% to 95%", "20% to 80%"), bands(seen.app, seen.label == 1), bands(others.score, others.ai))]
five = json.loads((O / "several_patches.json").read_text()); assert all(five[k]["images"] == 150 and abs(five[k]["app"] - x) < 1e-9 for k, x in (("docci", outside["docci"]["right"]["new as it is"]["share"]), ("diffusiondb", outside["diffusiondb"]["right"]["new as it is"]["share"]), ("phone", kept("new", "as it is"))))
five_val = json.loads((O / "several_patches_val.json").read_text()); assert five_val["centre patch"]["right"] == right
copies = json.loads((O / "near_copies.json").read_text()); assert copies["outside_images"] == len(each) + 150 and copies["dataset_images"] == 4250 and copies["within_4_bits"] == 0
def when(name): return [datetime.fromisoformat(x.replace("Z", "+00:00")) for x in (LOG / name).read_text().split("\n") if x]
def minutes(starts, ends): assert len(starts) == len(ends); return f"{round(sum((e - s).total_seconds() for s, e in zip(starts, ends)) / 60)} minutes"
stops = when("interrupted.txt") if (LOG / "interrupted.txt").exists() else []; resumes = when("resumed.txt") if (LOG / "resumed.txt").exists() else []
train_time = minutes(when("train_start.txt") + resumes, stops + when("train_end.txt"))
v = {"acc": pct(best["validation_accuracy"]), "n": right, "old_auc": f"{O6['frequency_svm']['validation_roc_auc']:.4f}", "old_brier": f"{O6['frequency_svm']['validation_brier_score']:.4f}", "r0": choice["r0"], "k_mad": choice["k_mad"],
     "model_rows": "\n".join(rows), "primary": key, "history_rows": "\n".join(history), "limits": Path(sys.argv[1]).read_text().rstrip(), "tests": Path(sys.argv[2]).read_text().rstrip(), "commit": (LOG / "commit.txt").read_text().strip(), "python": versions["python"],
     "extract_time": minutes(when("extract_start.txt"), when("extract_end.txt")), "train_time": train_time, "stops": len(stops), "config_hash": config_hash(load_config(R / "config_r2_blocks.yaml")), "model_hash": hashes[f"artifacts/models/{key}.joblib"],
     "auc": f"{best['validation_roc_auc']:.4f}", "brier": f"{best['validation_brier_score']:.4f}", "same_history": pct(C["same_history_accuracy"]), "q75": pct(checks["JPEG quality 75"]["accuracy"]),
     "ci": f"{100 * pair['ci_low']:.1f}% to {100 * pair['ci_high']:.1f}%", "outside_rows": "\n".join(outside_rows), "sd_found": one(outside["diffusiondb"]["right"]["new as it is"]["share"]), "large_kept": one(outside["docci"]["right"]["new as it is"]["share"]), "large_old": one(outside["docci"]["right"]["old as it is"]["share"]),
     "normal_low": one(min(outside[k]["right"]["new as it is"]["share"] for k in ("coco", "food101", "pets"))), "normal_high": one(max(outside[k]["right"]["new as it is"]["share"] for k in ("coco", "food101", "pets"))), "score_rows": "\n".join(score_rows), "phone_kept": one(kept("new", "as it is")), "phone_old": one(kept("old", "as it is")), "phone_1600": one(kept("new", "1600")), "closest": copies["closest_distance"], **{f"five_{n}": one(five[k]["mean of five"]) for n, k in (("large", "docci"), ("phone", "phone"), ("sd", "diffusiondb"))}, "five_val": pct(five_val["mean of five"]["accuracy"]), "too_small": 750 - checks["made 25% smaller"]["images"], "checkpoint_commit": subprocess.run(["git", "-C", str(R), "log", "-1", "--format=%h", "--", "docs/checkpoint/results"], capture_output=True, text=True, check=True).stdout.strip(), "fixed": pair["fixed"], "broken": pair["broken"], "png_kept": one(outside["flickr2k"]["right"]["new as it is"]["share"]), "square_n": len(square), "square_found": one((square["new as it is"] > .5).mean()), "square_jpeg": one((square["new JPEG 85"] > .5).mean()),
     "large_n": len(large), "large_wrong": int((large["new as it is"] > .5).sum()), "large_sure": int((large["new as it is"] > .95).sum()), "large_unsure": int(((large["new as it is"] > .5) & (large["new as it is"] <= .8)).sum())}
assert pair["new_right"] == right and pair["old_right"] == 605 and 605 + pair["fixed"] - pair["broken"] == right
assert new["config_sha256"] == v["config_hash"] == primary["config_sha256"]
REV = {"coco": "detection-datasets/coco@cf0b223323", "food101": "ethz/food101@83488de741", "pets": "timm/oxford-iiit-pet@089695c834", "diffusiondb": "poloclub/diffusiondb@fb620fbe49", "flickr2k": "yangtao9009/Flickr2K@790432e751", "docci": "storage.googleapis.com/docci (CC BY 4.0)", "phone": "storage.googleapis.com/hdrplusdata, 20171106/results_20171023 (CC BY-SA 4.0)"}
(R / "reports/r2_blocks/extra_checks.json").write_text(json.dumps({"note": "Descriptive checks made after training with artifacts/models/frequency_svm.joblib. They chose no model or setting and used no test image.", "model_sha256": v["model_hash"],
    "same_validation_images_as_the_recorded_model": pair, "validation_images_changed": {("as_is" if k == "app" else k): {n: r[n] for n in ("images", "photos", "accuracy", "ai_found", "real_kept")} for k, r in checks.items() if isinstance(r, dict)}, "largest_difference_between_app_and_training_scores": checks["largest_app_difference"],
    "other_public_sources": {k: {"dataset": REV[k], **o} for k, o in outside.items()}, "phone_photos": {"dataset": REV["phone"], **phone}, "large_photos_shrunk": json.loads((O / "size_curve.json").read_text()), "mean_score_of_five_patches": {k: {"images": r["images"], "right_with_the_centre_patch": r["app"], "right_with_the_mean_of_five": r["mean of five"]} for k, r in five.items()} | {"validation": five_val}}, indent=2) + "\n", encoding="utf-8")
Path(sys.argv[3]).write_text(json.dumps(v, indent=1, ensure_ascii=False)); print("\n".join(f"{k}: {x}" for k, x in v.items() if k not in ("limits", "tests")))
