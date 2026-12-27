"""List the video files of the AI-video and real-video collections once, with sizes; everything later works from this list."""
import warnings, time, re, collections; warnings.filterwarnings("ignore"); import pandas as pd; from huggingface_hub import HfApi
A = HfApi(token=False); R = ["Rapidata/text-2-video-human-preferences-seedance-1-pro", "Rapidata/text-2-video-human-preferences-veo3.1", "Rapidata/text-2-video-human-preferences-pika2.2", "Rapidata/text-2-video-human-preferences-veo3", "Rapidata/text-2-video-human-preferences", "Rapidata/text-2-video-human-preferences-moonvalley-marey", "Rapidata/text-2-video-human-preferences-wan2.1", "Rapidata/text-2-video-human-preferences-genmo-mochi-1", "Rapidata/text-2-video-human-preferences-veo2", "faridlab/deepaction_v1", "YF789/sora2", "yqi19/kling_generated_videos", "minh132/pexels-videos", "zzsi/animals_pexels", "VLM2Vec/videomme-rawvideo", "FastVideo/Mixkit-Src"]; o = []
for r in R:
    for k in range(4):
        try:
            i = A.dataset_info(r, files_metadata=True); v = [(r, i.sha, f.rfilename, f.size) for f in i.siblings if f.rfilename.lower().endswith((".mp4", ".mov", ".webm"))]; o += v; print(r.split("/")[1], len(v), "videos", round(sum(x[3] or 0 for x in v) / 1e9, 1), "GB", dict(collections.Counter(re.sub(r"/\d+$", "", "/".join(x[2].split("/")[:-1]))[:34] for x in v).most_common(24)), "e.g.", v[0][2][-60:] if v else ""); break
        except Exception as e: print(r, repr(e)[:90]); time.sleep(35)
    time.sleep(1)
pd.DataFrame(o, columns=["repo", "rev", "path", "size"]).to_csv("/tmp/claude-0/s/794284144744/scratchpad/v6/videos.csv", index=False)
