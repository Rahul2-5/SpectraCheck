"""Copy the finished run's records into the project and hash everything, models included, in the existing manifest format."""
import hashlib, json, shutil, sys
from pathlib import Path
S, R = Path("/tmp/claude-0/s/794284144744/scratchpad"), Path("/home/user/SpectraCheck"); RUN = Path("/content/ai-image-fft-detector")
A, P = "artifacts/r2_blocks", "reports/r2_blocks"; sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
result = json.loads((RUN / A / "training_results.json").read_text()); assert len(result["models"]) == 6 and result["test_features_read"] is False
files = {f"artifacts/{p.relative_to(RUN / A).as_posix()}": p for p in sorted((RUN / A).rglob("*")) if p.is_file()}
files |= {f"reports/{p.relative_to(RUN / P).as_posix()}": p for p in sorted((RUN / P).rglob("*")) if p.is_file()}; files["config_r2_blocks.yaml"] = RUN / "config_r2_blocks.yaml"
assert sha(files["config_r2_blocks.yaml"]) == sha(R / "config_r2_blocks.yaml")
for name, p in files.items():
    if p.suffix in {".json", ".md", ".csv", ".yaml"}: assert "/tmp/" not in p.read_text(encoding="utf-8") and "claude" not in p.read_text(encoding="utf-8").lower(), name
    if name.startswith("artifacts/models/") or name in {"config_r2_blocks.yaml", "artifacts/splits.json", "artifacts/splits.sha256"}: continue
    target = R / (A if name.startswith("artifacts/") else P) / name.split("/", 1)[1]; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target); assert sha(target) == sha(p)
(R / P / "model_hashes.json").write_text(json.dumps({k: sha(p) for k, p in sorted(files.items())}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(len(files), "files hashed;", *(f"{p.name} {p.stat().st_size/1e6:.1f} MB" for n, p in files.items() if "models/" in n), sep="\n  ")
