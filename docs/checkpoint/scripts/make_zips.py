"""usage: make_zips.py   Three zips that unpack inside the project folder: the demo's model, and the five others that only Phase 7 needs (the large pixel SVM by itself). Checks every file after writing."""
import hashlib, json, zipfile; from pathlib import Path
S = Path("/tmp/claude-0/s/794284144744/scratchpad"); RUN = Path("/content/ai-image-fft-detector/artifacts/r2_blocks/models"); H = json.loads(Path("/home/user/SpectraCheck/reports/r2_blocks/model_hashes.json").read_text())
sha = lambda b: hashlib.sha256(b).hexdigest(); names = sorted(p.name for p in RUN.glob("*.joblib")); assert len(names) == 6
for out, members in ((S / "spectracheck_demo_model.zip", ["frequency_svm.joblib"]), (S / "spectracheck_phase7_models_1.zip", [n for n in names if n not in ("frequency_svm.joblib", "pixel_svm.joblib")]), (S / "spectracheck_phase7_models_2.zip", ["pixel_svm.joblib"])):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for n in members: z.write(RUN / n, f"artifacts/r2_blocks/models/{n}")
    with zipfile.ZipFile(out) as z:
        for i in z.namelist(): assert sha(z.read(i)) == H[f"artifacts/models/{Path(i).name}"], i
    print(out, f"{out.stat().st_size / 1e6:.0f} MB", members)
