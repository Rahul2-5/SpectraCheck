"""bench2.py CHECKOUT: time per analysis on real pictures, by CPU time (the machine is busy)."""
import sys, time, os, json; R=sys.argv[1]; sys.path[:0]=[R, R+"/src"]; os.chdir(R)
import glob, io, numpy as np; from PIL import Image; S="/tmp/claude-0/s/794284144744/scratchpad"
from scripts import run_demo; from app.backend.demo import DemoOnlyService
import app.backend.demo as D; assert D.__file__.startswith(R)
class Plain:
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def map(self,f,x): return map(f,x)
if "plain" in sys.argv: D.ThreadPoolExecutor=Plain
if "limit" in sys.argv:
    from threadpoolctl import ThreadpoolController; T=ThreadpoolController(); old=DemoOnlyService._measure
    def one(self,*a,**k):
        with T.limit(limits=1,user_api="blas"): return old(self,*a,**k)
    DemoOnlyService._measure=one
t=time.perf_counter(); c=time.process_time(); s=DemoOnlyService(R, run_demo.demo_settings("newer_tools")); h=s.health(); assert h["ready"]; print("start", round(time.perf_counter()-t,2), "cpu", round(time.process_time()-c,2))
def big(w,h,k,q=92):
    f=sorted(glob.glob(S+"/ds/v4/train/photos/*.jpg")); f=[x for x in f if Image.open(x).size[0]>=w and Image.open(x).size[1]>=h][:4]; o=[]
    for x in f: b=io.BytesIO(); im=Image.open(x).convert("RGB").crop((0,0,w,h)); im.save(b,k,**({"quality":q} if k!="PNG" else {})); o.append(b.getvalue())
    return o
sets={"PNG 1024x1024": big(1024,1024,"PNG"), "WebP 1024x1024": big(1024,1024,"WEBP"), "JPEG 1920x1080": big(1920,1080,"JPEG"), "JPEG 4000x3000": big(4000,3000,"JPEG")}
s.analyze(sets["PNG 1024x1024"][0]); out={}
for n,P in sets.items():
    a=time.process_time(); w=time.perf_counter(); r=[]
    for _ in range(3): r=[s.analyze(p)["ai_probability"] for p in P]
    k=3*len(P); print(n, len(P), "cpu ms", round(1000*(time.process_time()-a)/k,1), "wall ms", round(1000*(time.perf_counter()-w)/k,1)); out[n]=r
json.dump(out,open(S+"/v6/fast/"+os.path.basename(R)+".json","w"))
