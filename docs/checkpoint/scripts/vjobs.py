"""Which videos are used for what. Clips of the same video, and the same prompt of the same tool, stay together."""
import sys, re, random; sys.path.insert(0, "/tmp/claude-0/s/794284144744/scratchpad/v6/py"); from listing import listing; import pandas as pd; random.seed(26); O = []; V6 = "/tmp/claude-0/s/794284144744/scratchpad/v6/"
def vids(r): d = listing(r); return d["rev"], [f[0] for f in d["files"] if f[0].lower().endswith((".mp4", ".mov", ".webm"))]
def add(r, rev, p, label, model, use, n=1): O.append(dict(repo=r, rev=rev, path=p, label=label, model=model, use=use, n=n))
r = "Rapidata/text-2-video-human-preferences-moonvalley-marey"; v, p = vids(r)
NAME = {"alpha": "Runway Gen-3 Alpha", "sora": "Sora", "hunyuan": "Hunyuan Video", "pika": "Pika", "pika2.2": "Pika 2.2", "ray2": "Luma Ray 2", "veo2": "Veo 2", "veo3": "Veo 3", "mochi-1-24-7-25": "Mochi 1", "wan2.1": "Wan 2.1 video", "seedance-1-pro-24-7-25": "Seedance 1 Pro", "marey-11-8-25": "Marey", "marey": "Marey"}
for x in p: k = re.sub(r"_\d+_\d+$", "", x.split("/")[-1][:-4]); add(r, v, x, "fake", NAME.get(k, k), "train")
r = "Rapidata/text-2-video-human-preferences-veo3.1"; v, p = vids(r)
for x in p: add(r, v, x, "fake", "Veo 3.1", "train")
r = "faridlab/deepaction_v1"; v, p = vids(r); by = {}
for x in p: by.setdefault(x.split("/")[0], []).append(x)
D = {"BDAnimateDiffLightning": "AnimateDiff Lightning", "CogVideoX5B": "CogVideoX 5B", "RunwayML": "Runway Gen-3", "StableDiffusion": "Stable Video Diffusion", "Veo": "Veo", "VideoPoet": "VideoPoet"}
for k, m in D.items():
    for x in random.sample(sorted(by[k]), min(110, len(by[k]))): add(r, v, x, "fake", m, "train")
for x in by["Pexels"]: add(r, v, x, "real", "Pexels videos", "train")
r = "YF789/sora2"; v, p = vids(r); by = {}
for x in p: by.setdefault(x.split("/")[0], []).append(x)
P = {"sora2_output": "Sora 2", "sora2pro_output": "Sora 2 Pro", "veo2-fast-components_output": "Veo 2 Fast", "veoveo3.1components_output": "Veo 3.1", "viduq2_output": "Vidu Q2"}
for k in by:
    for x in random.sample(sorted(by[k]), min(60, len(by[k]))): add(r, v, x, "fake", P.get(k, k), "train")
r = "FastVideo/Mixkit-Src"; v, p = vids(r); by = {}
for x in p: by.setdefault(re.sub(r"_clip_\d+$", "", x.split("/")[-1][:-4]), []).append(x)
for k in random.sample(sorted(by), min(1300, len(by))): add(r, v, random.choice(by[k]), "real", "Mixkit videos", "train")
print("different Mixkit videos", len(by))
r = "minh132/pexels-videos"; v, p = vids(r)
for x in p: add(r, v, x, "real", "Pexels videos", "train")
r = "VLM2Vec/videomme-rawvideo"; v, p = vids(r); p = sorted(p); random.shuffle(p)
for i, x in enumerate(p): add(r, v, x, "real", "YouTube videos (Video-MME)", "train" if i < 560 else "choose" if i < 720 else "final", 2 if i < 560 else 1)
d = pd.DataFrame(O); print(d.groupby(["use", "label", "model"]).size().to_string()); d.sample(frac=1, random_state=1).query("use != 'final'").to_csv(V6 + "vjobs.csv", index=False); d.query("use == 'final'").to_csv(V6 + "vjobs_final.csv", index=False)
