"""Families of AI tools for the page and the README; every model name of the training list must have one."""
import json, re; S = "/tmp/claude-0/s/794284144744/scratchpad"; T = json.load(open(S + "/study/tools.json"))
NEW = {"GPT Image 1 and 1.5": ["gpt-image-1", "GPT Image 1.5 (High)"], "GPT Image 2": ["GPT Image 2.0", "GPT Image 2.5 (Sunburst)", "GPT Image 2.5 (Flare)", "GPT Image 2.6 (Sunburst)", "GPT Image 2.6 (Flare)"],
"Flux 1 and its variants": ["FLUX.1 Krea [dev]"], "Flux 2": ["FLUX.2", "FLUX.2 klein 4B", "FLUX.2 klein 9B", "FLUX.2 dev", "FLUX.2 flex", "FLUX.2 max", "FLUX.2 pro"], "Flux 3": ["FLUX 3 klein", "FLUX.3 klein", "FLUX 3 Image", "FLUX 3.1 Image"],
"Z-Image": ["Z-Image Turbo"], "Stable Diffusion 3.5": ["Stable Diffusion 3.5 Large"], "Stable Diffusion 1.4 and 1.5": ["Stable Diffusion (DiffusionDB)"],
"Grok image tools": ["Grok Image Imagine 2.0 (Medium)", "Grok Image Imagine 2.0 (Thinking)", "Grok Imagine Image 2.0", "Grok Imagine Image", "Grok Imagine Image (quality)"],
"Qwen Image": ["Qwen-Image", "Qwen-Image 2.0 Pro", "Qwen-Image 2.1", "Qwen-Image-3.0"], "Imagen 3 and 4": ["Imagen 3", "Imagen 4", "Imagen 4 Ultra", "Imagen 4 Fast"], "Nano Banana": ["nano-banana-2", "Nano Banana", "nano-banana-pro", "nano-banana-2.1", "Nano Banana 2.1 (High Thinking)"],
"Ideogram 4": ["Ideogram 4.0 Quality", "Ideogram 4.5 Quality", "Ideogram 4.6 Quality"], "Pruna P-Image and P-Ideogram": ["Pruna P-Image", "Pruna-P-Ideogram (High)", "Pruna-P-Ideogram (Medium)", "Pruna-P-Ideogram (Low)", "Pruna-P-Ideogram (Very Low)"],
"Seedream 4": ["seedream-v4.0", "seedream-v4.5", "Seedream 4.5"], "Seedream 5": ["Seedream 5.0 Lite", "Seedream 5.0 Pro", "Seedream 5.5"], "Muse Image": ["Muse Image"], "Hunyuan Image 3": ["HunyuanImage 3.0"], "Reve 2.1": ["Reve 2.1"], "Wan 2": ["Wan 2.7 Pro"], "FIBO 2.0": ["FIBO 2.0"], "Luma UNI 1.1": ["Luma UNI 1.1 Max"],
"HiDream O1": ["HiDream O1", "HiDream-O1-Image-2"], "SenseNova U1.5": ["SenseNova U1.5 Lite"], "Kling": ["Kling Image 4.0"], "MAI-Image": ["MAI-Image-2.7", "MAI-Image 2.5"], "MiniMax H3": ["MiniMax H3 Image"], "ERNIE Image": ["ERNIE Image"], "Recraft 4.1": ["Recraft V4.1 Utility Pro"]}
move = {"GPT Image 1": "GPT Image 1 and 1.5", "Nano Banana 2": "Nano Banana", "Seedream 4 and 4.5": "Seedream 4", "Wan 2.1 and 2.2": "Wan 2", "Kling 2.5": "Kling"}
for a, b in move.items(): NEW.setdefault(b, []).extend(T.pop(a))
for k, v in NEW.items(): T[k] = list(dict.fromkeys(T.get(k, []) + v))
FAMILY = {m: f for f, ms in T.items() for m in ms}; same = lambda n: re.sub(r"[^a-z0-9]", "", n.lower().replace("flux.3 klein", "flux 3 klein").replace("stable-diffusion-v1-5", "sd-1.5").replace("project SD1.5".lower(), "sd-1.5").replace("stable diffusion 3.5 large", "sd-3.5"))
if __name__ == "__main__":
    import pandas as pd; d = pd.read_csv(S + "/v4/training_images.csv.gz", keep_default_na=False); a = d[d.label == "fake"]; print("without a family:", set(a.model) - set(FAMILY)); c = a.model.map(FAMILY).value_counts(); print(len(c), "families;", a.model.nunique(), "names;", a.model.map(same).nunique(), "different tools"); print(c.to_dict())
