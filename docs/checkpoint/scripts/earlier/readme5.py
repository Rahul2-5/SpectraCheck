"""Write docs/newer_tools_study/README.md from the saved results of the last check."""
import json; S = "/tmp/claude-0/s/794284144744/scratchpad/v4/"; P = "/home/user/SpectraCheck/docs/newer_tools_study/README.md"
R = json.load(open(S + "result5/results.json")); G, C, N = R["groups"], R["changed_images"], R["notes_in_files"]; old = open(S + "readme_new.md", encoding="utf-8").read(); U = json.load(open(S + "unlearned.json"))
def part(a, b): i = old.index(a); return old[i:old.index(b, i)]
T = "| Check images | Images | New model | New model, picture only | Model before |\n| --- | ---: | ---: | ---: | ---: |\n"
for k, g in G.items():
    b = "**" if k.startswith("All") else ""; T += f"| {b}{k}{b} | {g['images']:,} | {b}{g['right_new']}%{b} ({g['interval_95_new'][0]:.0f}–{g['interval_95_new'][1]:.0f}) | {g['right_picture']}% | {g['right_before']}% |\n"
names = {"as uploaded": "as uploaded", "JPEG 90": "saved as JPEG, quality 90", "JPEG 80": "saved as JPEG, quality 80", "WebP 80": "saved as WebP, quality 80", "like a chat app, at most 1,600 pixels, JPEG 75": "like a chat app: at most 1,600 pixels, JPEG quality 75", "small phone copy, at most 960 pixels, JPEG 70": "small chat copy: at most 960 pixels, JPEG quality 70", "website copy, at most 1,024 pixels, WebP 85": "website copy: at most 1,024 pixels, WebP quality 85", "shrunk": "at most 1,024 pixels, not saved again", "cropped": "JPEG 85, cut by 1 to 15 pixels, JPEG 85", "like a screenshot": "like a screenshot: shrunk to 60–90%"}
V = "| Version | AI images found | Photos kept | Other pictures by people kept |\n| --- | ---: | ---: | ---: |\n"
for k, n in names.items(): c = C[k]; V += f"| {n} | {c['ai_found_new']:.0f}% ({c['ai_found_before']:.0f}%) | {c['photos_kept_new']:.0f}% ({c['photos_kept_before']:.0f}%) | {c['made_by_people_kept_new']:.0f}% ({c['made_by_people_kept_before']:.0f}%) |\n"
a, r, h, d = G["All AI images"], G["All real photos"], G["All pictures made by people that are no photos"], G["AI images from Reddit, mostly stills from AI videos (OpenFake)"]; w = C["website copy, at most 1,024 pixels, WebP 85"]; w8 = C["WebP 80"]; L, B = G["Made by people: logos"], G["Made by people: book covers"]
text = f'''# Newer AI tools: a separate demo model

**An option in the demo since 25 December 2026, improved on 26 December at the user's request.** It
is not part of the research. The project plan excludes tests across AI tools and deep-learning
detectors, so this model must not be used in Phase 7 or in the final report without the supervisor's
consent.

## Why

The demo was tried with recent AI images and called many of them real. The reason: the project's
model has only ever seen images from Stable Diffusion v1.5. A first model for newer tools was better,
but it still called two of the user's own AI images real, with unsure scores. So it was improved:

1. **More of the newest tools.** 21,846 AI images in training instead of 13,969.
2. **Smaller and compressed copies.** Both classes are also trained on copies like those from websites
   and chat apps.
3. **Pictures made by people that are no photos.** Charts, logos, posters, paintings, diagrams and
   screenshots, see "Independent review". With them there are 16,694 real pictures in training
   instead of 13,876.
4. **Notes in the file.** A mark of an AI tool or camera data in the metadata is one more factor.

The page also says **"Not sure"** for scores from 20% to 80% instead of naming a class.

## Result

Measured once, at the very end, on images that were not used for training or for choosing. Every image
went through the demo itself, exactly like an upload. "Model before" is the first model for newer
tools. The project's `r2_blocks` model was not measured here; on the first check it found 23.3% of
the AI images.

{T}
In brackets: the 95% confidence interval for images like these. The real uncertainty is larger: the
Rapidata images come from only {U["prompts"]} prompts, and for other AI tools the numbers will differ.

What the numbers mean:

- **Most of the gain is on tools it has learned.** All Rapidata tools were also in training, with other
  prompts. The OpenFake test has {U["n"]} images from {U["tools"]} tools or versions without training images: the new
  model finds {U["new"]:.0f}% of them ({U["picture"]:.0f}% by the picture alone), the one before {U["before"]:.0f}%.
- **Expect less for tools that come out later.** On a sample of the newest tools the model before, which
  had not learned most of them, found only about 65%.
- **AI images from Reddit** are the weak point: {d["right_new"]}% found, before {d["right_before"]}%. They are mostly stills from AI
  videos. For {d["unsure_new"]:.0f}% of them the page says "Not sure".
- **"Not sure" is the answer for {a["unsure_new"]:.0f}% of the AI images and {r["unsure_new"]:.0f}% of the photos.** {a["clearly_right_new"]:.0f}% of the AI images
  are clearly called AI and {a["clearly_wrong_new"]:.0f}% clearly real; {r["clearly_wrong_new"]:.0f}% of the photos are clearly called AI. The table counts a
  score above 50% as AI.
- **Other pictures made by people** come from seven kinds of collections; six of them were not used in
  training. {h["right_new"]}% are kept as real. **Logos stay a weak point:** only {L["right_new"]:.0f}% are kept (before {L["right_before"]:.0f}%), and
  {L["clearly_wrong_new"]:.0f}% are clearly called AI. Book covers are kept in {B["right_new"]:.0f}% of the cases. Modern digital art was not tested.
- The labels are those of the public collections. The demo refused {R["refused"]} more images, because they are
  above its size limits.

These numbers are for one mix of images. With other tools or other kinds of pictures they will differ.

## Notes in the file

`app/backend/file_notes.py` looks for a mark of an AI tool and for camera data. The weights and the
counts behind them are in `config_newer_tools.yaml`; they were set before the check.

- **In the check** {N["ai_images_with_a_mark"]} of the {a["images"]:,} AI images had a mark and {N["photos_with_camera_data"]} of the {r["images"]+h["images"]:,} real pictures had camera data.
  {"No image of the other class had it." if N["photos_with_a_mark"] == N["ai_images_with_camera_data"] == 0 else f"{N['photos_with_a_mark']} real pictures had a mark and {N['ai_images_with_camera_data']} AI images had camera data."} The notes corrected {N["answers_corrected"]} answers and made {N["answers_made_wrong"] or "none"} wrong.
- **They help only with original files.** Websites and chat apps such as WhatsApp usually remove them.
  A missing note counts for neither side.
- **They are not proof.** Anybody can delete or add them. That is why camera data counts less than its
  numbers would allow.
- **File type and picture size are not used.** They would separate these collections well and say
  nothing about other images.

## Images that were changed afterwards

The images of the check, saved again or made smaller with `scripts/recipe.py check`. Picture only,
because saving removes the notes. In brackets: the model before.

{V}
- **The original file gives the best answer.**
- **WebP is a weak point:** {100-w8["photos_kept_new"]:.0f}% of the photos saved as WebP and {100-w["photos_kept_new"]:.0f}% of the website copies are called AI.
- **Very small copies are unreliable.** On images for choosing, shrunk to 512 pixels on the shortest side
  and saved as JPEG, it finds 62% of the AI images and keeps 90% of the photos. At 384 pixels it is
  50% and 83%.

## Independent review

A separate agent tried to disprove the result of the first improved version. It had not taken part
in making the model.

- **The numbers held.** That version found 86.1% of 1,543 AI images and kept 95.4% of 1,080 photos (the
  model before: 69.2% and 94.1%). The agent got the same from the saved answers and from 132 images
  that it scored with its own code. No training image and no near copy was among the check images;
  for 10,534 older training images only the hashes could be compared.
- **It found a serious fault.** That version called most charts, drawings and screenshots made by people
  AI: 44 of 48 simple charts and drawings, the model before 3 of 48. Its training had many AI-made
  logos and posters, but no such pictures made by people. On 300 pictures for choosing it kept only
  56%. With 1,520 of them in training it keeps 93%. In the agent's own test, now 10 of the 48 are
  called AI. This fixed version is the one described here, and it was checked on new images. The
  review was not repeated.
- **Size and file type.** In that sample, picture size alone separated the classes better (97%) than the
  model (91%), because AI tools use fixed sizes. The model never gets the size. Cut to the same size
  and saved as the same JPEG, it still found 76% of the AI images and kept 92% of the photos.
- **Notes.** All 259 AI marks and 13 camera notes were really in the files. Nine marks of one program
  were missed; they are read now.

'''
traps = part("## Three traps on the way", "## How the model works").replace("+1.6 points for original files, -1.6 for JPEG and -3.5 for WebP", "+0.3 points for original files, -1.6 for JPEG and +1.2 for WebP")
assert "+0.3 points" in traps; traps = traps.replace("Two more came up with the improved model:", "Three more came up with the improved model:").replace("   images for choosing).\n", "   images for choosing).\n6. **Kinds of pictures.** If only AI images show logos and charts, the model learns \"flat picture means\n   AI\". See \"Independent review\".\n"); assert "6. **Kinds" in traps
how = part("## How the model works", "## Files")
def rep(s, x, y): assert s.count(x) == 1, x; return s.replace(x, y)
how = rep(how, "- It learned from 21,846 AI images from 41 families of AI tools and 15,174 real photos, each in up to\n  five versions: 131 different tools and versions.", "- It learned from 21,846 AI images from 41 families of AI tools (131 different tools and versions) and\n  16,694 real pictures, among them 1,520 that are no photos, each in up to five versions.")
how = rep(how, "- Seven candidates were compared on 2,050 other images. Networks of twice the width were 0.1 points\n  better there and kept fewer photos, so the size stayed the same.\n", "- Eight candidates were compared on 2,350 other images. Networks of twice the width were 0.1 points\n  better there and kept fewer photos, so the size stayed the same.\n")
low = old[old.index("## Files"):]
low = rep(low, "| `first_check_images.csv.gz` | the final check of the first model (`score_new`) and `r2_blocks` (`score_main`). Many of these images were used for choosing this time. |", "| `earlier_check_images.csv.gz` | the images of the two earlier checks. They are used up; many of the first check were used for choosing this time. |")
low = rep(low, "b5299905992c2664bf792dc498234e3c23453f1a437f3004a28810f615cdf327", "0c2a4bcc79852217a8cf7af7d0e13c6ac1bad7c03b532096fe6821aad845fa65")
low = rep(low, "- **Both sets of check images are used up.** Choosing a changed model by these tables would make its\n  result look better than it is.", "- **All three sets of check images are used up.** Choosing a changed model by these tables would make\n  its result look better than it is.")
low = rep(low, "- **Photos saved as WebP** are the weak point on the other side.", "- **Photos saved as WebP** are a weak point on the other side.")
low = rep(low, "| [Nano Banana Pro](", "| Pictures made by people: [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA), [WaveUI](https://huggingface.co/datasets/agentsea/wave-ui-25k), [logos](https://huggingface.co/datasets/logo-wizard/modern-logo-dataset), [film posters](https://huggingface.co/datasets/skvarre/movie_posters-100k), [WikiArt](https://huggingface.co/datasets/huggan/wikiart), [AI2D](https://huggingface.co/datasets/lmms-lab/ai2d), [DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA), [InfographicVQA and Rico](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) | training; WikiArt also check | GPL 3.0, none, CC BY-NC 3.0, none, unknown, none, Apache 2.0, none |\n| Pictures made by people: [ArxivCap](https://huggingface.co/datasets/MMInstruction/ArxivCap), [website screenshots](https://huggingface.co/datasets/Zexanima/website_screenshots_image_dataset), [ScreenSpot](https://huggingface.co/datasets/rootsautomation/ScreenSpot), [logos](https://huggingface.co/datasets/iamkaikai/amazing_logos_v4), [OCR-VQA](https://huggingface.co/datasets/howard-hou/OCR-VQA), [ScienceQA](https://huggingface.co/datasets/lmms-lab/ScienceQA) | check | CC BY 4.0, MIT, Apache 2.0, none, none, none |\n| [Nano Banana Pro](")
low = rep(low, "[Qwen-Image 2.1](https://huggingface.co/datasets/webshart/qwen-image-2.1-generated-images) | check |", "[Qwen-Image 2.1](https://huggingface.co/datasets/webshart/qwen-image-2.1-generated-images) | second check |")
low = rep(low, "The third command takes about two hours on four processor cores, and training needs about 7 GB of\nmemory.", "The third command takes about two hours on four processor cores, and training needs about 8 GB of\nmemory.")
out = text + traps.rstrip() + "\n\n" + how.rstrip() + "\n\n" + low; assert "@@" not in out; open(P, "w", encoding="utf-8").write(out); print(out[out.index("## Result"):out.index("## Independent review")])
