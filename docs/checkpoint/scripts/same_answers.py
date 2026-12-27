"""The answers of the branch and of the new code on many real files of every kind."""
import sys, os, json, glob, random; R=sys.argv[1]; sys.path[:0]=[R, R+"/src"]; os.chdir(R); S="/tmp/claude-0/s/794284144744/scratchpad"
from scripts import run_demo; from app.backend.demo import DemoOnlyService; s=DemoOnlyService(R, run_demo.demo_settings("newer_tools")); fs=[]
for d in ("ds/v5/final/*","ds/v4/final/*","ds/v6/choose/graphics","ds/v6/train/graphics","ds/v4/train/photos"): g=[f for f in sorted(glob.glob(f"{S}/{d}/*")) if f.rsplit(".",1)[-1] in ("png","jpg","webp","jpeg")]; fs+=random.Random(3).sample(g,min(30,len(g)))
o={}
for f in fs:
    try: r=s.analyze(open(f,"rb").read()); o[f]=[r["ai_probability"],r["label"],r["file_notes"],r["caution"],r["rapsd"]["log_power"]]
    except ValueError as e: o[f]=str(e)
json.dump(o,open(f"{S}/v6/fast/equal_{os.path.basename(R)}.json","w")); print(len(o))
