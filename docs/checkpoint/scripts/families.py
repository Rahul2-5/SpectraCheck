"""Family of an AI tool from its name; tools that are not known keep their own name."""
import sys, re; S = "/tmp/claude-0/s/794284144744/scratchpad"; sys.path.insert(0, S + "/v4"); from tools import FAMILY, same
BY = {}; [BY.setdefault(same(m.removeprefix("rapid ").removeprefix("other ")), f) for m, f in FAMILY.items()]
RULES = [(r"^gpt-image-1", "GPT Image 1 and 1.5"), (r"^gpt-image-2", "GPT Image 2"), (r"^ernie", "ERNIE Image"), (r"^diffusiondb", "Stable Diffusion 1.4 and 1.5"), (r"^z-?image", "Z-Image"), (r"^flux ?\.?3", "Flux 3"), (r"^flux ?\.?2", "Flux 2"), (r"midjourney ?v?_?5|midjourneyv5", "Midjourney 5"), (r"midjourney ?v?_?-?6|midjourneyv6", "Midjourney 6"), (r"midjourney-7", "Midjourney 7"), (r"firefly", "Adobe Firefly"), (r"dalle?-?2", "DALL-E 2"), (r"dalle?-?3", "DALL-E 3"), (r"ideogramv1", "Ideogram 1"), (r"ideogramv2|ideogram-2", "Ideogram 2"), (r"imagen3", "Imagen 3 and 4"), (r"flux-dev|flux-schnell", "Flux 1 and its variants"), (r"seedream-v?4", "Seedream 4"), (r"seedream-v?5", "Seedream 5"), (r"flux\.2 large", "Flux 2"),
 (r"^veo|google video", "Veo"), (r"^sora", "Sora"), (r"^wan.*(video|2\.5)", "Wan video"), (r"kling", "Kling"), (r"^pika", "Pika"), (r"^runway", "Runway"), (r"^luma ray", "Luma Ray"), (r"hunyuan video", "Hunyuan Video"), (r"seedance", "Seedance"), (r"^reddit", "AI pictures from Reddit (tool not named)"), (r"lcm_lora_sdv15", "Stable Diffusion 1.4 and 1.5"), (r"^sdxl lightning|lcm_lora_s[sd]", "SDXL and its variants"), (r"stable_cascade", "Stable Cascade"), (r"kandinsky_2_2", "Kandinsky 2.2"), (r"decidiffusionv2", "DeciDiffusion 2"), (r"^kvikontent", "Midjourney look-alikes (community)"), (r"^hourglass", "Hourglass diffusion"), (r"^mochi", "Mochi"), (r"^cogvideo", "CogVideoX")]
def family(name):
    n = str(name).removeprefix("rapid ").removeprefix("other ")
    if n in FAMILY: return FAMILY[n]
    if same(n) in BY: return BY[same(n)]
    for p, f in RULES:
        if re.search(p, n.lower()): return f
    return n
