# Newer AI tools: a separate demo model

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

| Check images | Images | New model | New model, picture only | Model before |
| --- | ---: | ---: | ---: | ---: |
| AI images, newest tools, new prompts (Rapidata) | 461 | 93.3% (91–95) | 91.5% | 66.4% |
| AI images (OpenFake test) | 189 | 93.1% (89–96) | 91.0% | 88.4% |
| AI images from Reddit, mostly stills from AI videos (OpenFake) | 281 | 68.7% (63–74) | 68.7% | 69.4% |
| Real photos (OpenFake test) | 171 | 93.0% (88–96) | 91.2% | 90.6% |
| Everyday photos (Flickr30k) | 130 | 93.1% (87–96) | 93.1% | 89.2% |
| Large camera photos (Unsplash) | 122 | 100.0% (97–100) | 100.0% | 100.0% |
| Everyday photos taken by blind people (VizWiz) | 127 | 96.9% (92–99) | 96.9% | 92.9% |
| Made by people: figures from research papers | 80 | 90.0% (82–95) | 90.0% | 88.8% |
| Made by people: website screenshots | 80 | 98.8% (93–100) | 98.8% | 97.5% |
| Made by people: desktop and phone screens | 60 | 86.7% (76–93) | 86.7% | 88.3% |
| Made by people: logos | 80 | 45.0% (35–56) | 45.0% | 31.2% |
| Made by people: book covers | 80 | 72.5% (62–81) | 72.5% | 76.2% |
| Made by people: school pictures | 60 | 93.3% (84–97) | 93.3% | 68.3% |
| Made by people: paintings | 80 | 98.8% (93–100) | 98.8% | 93.8% |
| **All AI images** | 931 | **85.8%** (83–88) | 84.5% | 71.8% |
| **All real photos** | 550 | **95.5%** (93–97) | 94.9% | 92.9% |
| **All pictures made by people that are no photos** | 520 | **83.1%** (80–86) | 83.1% | 77.7% |

In brackets: the 95% confidence interval for images like these. The real uncertainty is larger: the
Rapidata images come from only 64 prompts, and for other AI tools the numbers will differ.

What the numbers mean:

- **Most of the gain is on tools it has learned.** All Rapidata tools were also in training, with other
  prompts. The OpenFake test has 62 images from 10 tools or versions without training images: the new
  model finds 87% of them (86% by the picture alone), the one before 86%. That is no real gain.
- **Expect less for tools that come out later.** On a sample of the newest tools the model before, which
  had not learned most of them, found only about 65%.
- **AI images from Reddit** are the weak point: 68.7% found, before 69.4%. They are mostly stills from AI
  videos. For 57% of them the page says "Not sure".
- **"Not sure" is the answer for 30% of the AI images and 12% of the photos.** 66% of the AI images
  are clearly called AI and 3% clearly real; 2% of the photos are clearly called AI. The table counts a
  score above 50% as AI.
- **Other pictures made by people** come from seven kinds of collections; six of them were not used in
  training. 83.1% are kept as real. **Logos stay a weak point:** only 45% are kept (before 31%), and
  46% are clearly called AI. Book covers are kept in 72% of the cases. Modern digital art was not tested.
- The labels are those of the public collections. The demo refused 10 more images, because they are
  above its size limits.

These numbers are for one mix of images. With other tools or other kinds of pictures they will differ.

## Notes in the file

`app/backend/file_notes.py` looks for a mark of an AI tool and for camera data. The weights and the
counts behind them are in `config_newer_tools.yaml`; they were set before the check.

- **In the check** 137 of the 931 AI images had a mark and 11 of the 1,070 real pictures had camera data.
  No image of the other class had it. The notes corrected 15 answers and made none wrong.
- **They help only with original files.** Websites and chat apps such as WhatsApp usually remove them.
  A missing note counts for neither side.
- **They are not proof.** Anybody can delete or add them. That is why camera data counts less than its
  numbers would allow.
- **File type and picture size are not used.** They would separate these collections well and say
  nothing about other images.

## Images that were changed afterwards

The images of the check, saved again or made smaller with `scripts/recipe.py check`. Picture only,
because saving removes the notes. In brackets: the model before.

| Version | AI images found | Photos kept | Other pictures by people kept |
| --- | ---: | ---: | ---: |
| as uploaded | 84% (72%) | 95% (93%) | 83% (78%) |
| saved as JPEG, quality 90 | 78% (66%) | 95% (94%) | 85% (79%) |
| saved as JPEG, quality 80 | 82% (61%) | 94% (94%) | 87% (84%) |
| saved as WebP, quality 80 | 81% (60%) | 88% (89%) | 80% (72%) |
| like a chat app: at most 1,600 pixels, JPEG quality 75 | 78% (54%) | 93% (93%) | 89% (84%) |
| small chat copy: at most 960 pixels, JPEG quality 70 | 78% (54%) | 88% (91%) | 86% (82%) |
| website copy: at most 1,024 pixels, WebP quality 85 | 81% (61%) | 83% (88%) | 79% (71%) |
| at most 1,024 pixels, not saved again | 83% (67%) | 92% (89%) | 80% (72%) |
| JPEG 85, cut by 1 to 15 pixels, JPEG 85 | 73% (54%) | 96% (96%) | 90% (82%) |
| like a screenshot: shrunk to 60–90% | 77% (62%) | 96% (92%) | 78% (69%) |

- **The original file gives the best answer.**
- **WebP is a weak point:** 12% of the photos saved as WebP and 17% of the website copies are called AI.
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

## Three traps on the way

A model finds every shortcut that the images offer. Check any new model for these:

1. **File type.** Photos are JPEG files, AI images are often PNG files. A first model had also
   learned "WebP means AI": it called 31% of real photos AI as soon as they were saved as WebP.
   Now both classes are trained on the same kinds of re-saved copies.
2. **Position of the patches.** JPEG and WebP store a picture in blocks of 8 and 16 pixels. AI
   images have even sizes, so the patches at their quarter points start exactly on a block; in most
   photos they don't. The next model used this: when its patches were moved by a few pixels, it
   found only 43% instead of 89% of the AI images saved as JPEG. Now every patch starts on a block,
   and part of the training copies are moved at random. In the same test the new model's average
   accuracy falls by 4 points at most.
3. **Kinds of photos.** Trained only with stock photos and website images, a model called 72% of
   the project's own small photos AI. Now six photo sources take part, including phone photos.

Three more came up with the improved model:

4. **Unequal copies.** The web and chat copies could not be made for all older training images, and
   there were more of AI images than of photos. A model trained that way leaned towards AI for such
   copies. Now both classes count the same inside every kind of copy.
5. **Moved patches.** Moving the patches by 1 to 15 pixels changes the new model's average accuracy by
   +0.3 points for original files, -1.6 for JPEG and +1.2 for WebP (about 160 images per class from the
   images for choosing).
6. **Kinds of pictures.** If only AI images show logos and charts, the model learns "flat picture means
   AI". See "Independent review".

The project's `r2_blocks` model was checked for the second trap, too. Moving its patches by a few
pixels changes its average accuracy on 200 of the project's validation images per class by 0.5 to 1
point for original and JPEG files and by 3 points for WebP files.

## How the model works

- Five 256 x 256 patches per image, each treated by the project's `preprocess_image`.
- The same 586 frequency features per patch as in `config_r2_blocks.yaml`.
- Two small neural networks on these features give a score: one judges each patch, the other the
  mean and the spread of all five patches. A third, very small model turns both scores into a
  probability. Together they were better than either alone on validation images.
- Models of the same kind as the project's SVM were tried first. On validation images they were
  right about 3 points less often, and more training images did not help them.
- The project plan excludes deep-learning detectors. These networks have two hidden layers and see
  only the 586 frequency values of a patch, never the picture. It is still one more reason to keep
  this model out of the research.
- It learned from 21,846 AI images from 41 families of AI tools (131 different tools and versions) and
  16,694 real pictures, among them 1,520 that are no photos, each in up to five versions. For 10,534
  older images only the first three versions exist, because the images were no longer on disk.
- Eight candidates were compared on 2,350 other images. Networks of twice the width were 0.1 points
  better there and kept fewer photos, so the size stayed the same.
- In the demo, the notes in the file are added to this score.

## Files

| File | Content |
| --- | --- |
| `training_images.csv.gz` | every training image: file hash, label, tool or photo source, place in the public dataset |
| `check_images.csv.gz` | the same for the final check, with the scores of both models, the score of the picture alone and the note found in the file |
| `earlier_check_images.csv.gz` | the images of the two earlier checks. They are used up; many of the first check were used for choosing this time. |
| `results.json` | the numbers behind the tables: `new`, `picture` (new model without the notes) and `before` |
| `scripts/` | download, measurements, training, check |
| [`config_newer_tools.yaml`](../../config_newer_tools.yaml) | the model's settings in the demo |
| [`model_record.json`](../../artifacts/newer_tools/model_record.json) | the model's hash, and everything the page says about it |

There are no images, measurements or models in Git. The model file is
`spectracheck_newer_tools_model_2.zip` (SHA-256 of the model:
`0c2a4bcc79852217a8cf7af7d0e13c6ac1bad7c03b532096fe6821aad845fa65`). The first model's file does not
fit any more; the demo refuses it.

## Repeat it

From this folder, with the project installed as in `CLAUDE.md`. IMAGES and FEATURES are folders
outside the project, about 30 GB and 3 GB. DATA is the project's data folder `aidetect/r2/data`.

```bash
python scripts/collect.py IMAGES
python scripts/collect.py --project DATA IMAGES/project
python scripts/recipe.py train FEATURES/all IMAGES/*/
python scripts/train.py frequency_model.joblib FEATURES/all
```

The first command downloads from Hugging Face and Google's public storage, without an account or cost,
and compares every image with its recorded hash. It was tried with 5 to 30 images per source, not with
all. The third command takes about two hours on four processor cores, and training needs about 8 GB of
memory. The same images give the same measurements. A newly trained model is nearly, not exactly, the
same; here it would also learn from the copies that were missing this time. The demo accepts it only
after its hash has been written into `model_record.json`.

`scripts/check.py` sends images through the demo and saves its answers. It needs the model file in
its place, see below.

## Use it in the demo

Since 27 December an analysis takes 54 to 108 ms instead of 238 to 469 ms (pictures of 1 to 12 million
pixels, measured on one machine), with the same answers. For this profile the demo measures patches with
[`app/backend/fast_features.py`](../../app/backend/fast_features.py); its tests compare it with the project's
own code.

Unpack `spectracheck_newer_tools_model_2.zip` in the project folder. It holds
`artifacts/newer_tools/models/frequency_model.joblib`. Then start the demo with the new model:

```bash
python scripts/run_demo.py --profile newer_tools
```

With this profile the page says that it is a separate demo model, how many tools it has learned and
where it is weak. Without `--profile` the demo still shows the project's own model. The freeze and
the test evaluation refuse the new profile.

## If someone continues

- **All three sets of check images are used up.** Choosing a changed model by these tables would make
  its result look better than it is. The next final check needs new images.
- **Most likely to help:** training images from tools that come out later, stills from AI videos, and
  more logos and book covers made by people. The model learns what it is shown and little about the rest.
- **Photos saved as WebP** are a weak point on the other side. More kinds of photos in training helped
  a little; web copies of all older photos were not possible, because the images were gone.
- **Tried without a clear gain:** wider networks, several networks together, and 13 instead of 5
  patches per image.

## Data sources

| Source | Used for | Licence stated there |
| --- | --- | --- |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) | training and check | CC BY-NC 4.0 |
| The project's Tiny-GenImage training images | training | CC BY-NC-SA 4.0 |
| [Rapidata benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) | training and check, other prompts | CC BY 4.0 |
| [Open Images](https://huggingface.co/datasets/finedet/openimages) | training | CC BY 4.0 |
| [SUN397](https://huggingface.co/datasets/1aurent/SUN397) | training | none |
| [SPAQ phone photos](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets) | training | CC BY-SA 4.0; SPAQ's own terms were not checked |
| [CommonCatalog, Flickr photos](https://huggingface.co/datasets/common-canvas/commoncatalog-cc-by) | training and check | CC BY 4.0 |
| Newer AI tools: [FLUX.2 klein](https://huggingface.co/datasets/agentlans/FLUX.2-klein-4B-stock-photos), [Z-Image Turbo](https://huggingface.co/datasets/lrzjason/ZImageTurboGen), [three tools](https://huggingface.co/datasets/ANWERFATEHY/768px-AI-generated-images), [FLUX.2](https://huggingface.co/datasets/FredyRivera-dev/Flux2-Image) | training | CC0 1.0, Apache 2.0, Apache 2.0, Apache 2.0 |
| Photos of an earlier check: [COCO](https://huggingface.co/datasets/detection-datasets/coco), [Food-101](https://huggingface.co/datasets/ethz/food101), [Oxford pets](https://huggingface.co/datasets/timm/oxford-iiit-pet), [Flickr2K](https://huggingface.co/datasets/yangtao9009/Flickr2K), [DOCCI](https://huggingface.co/datasets/google/docci), [HDR+](https://hdrplusdata.org/dataset.html) | training | none, unknown, CC BY-SA 4.0, Apache 2.0, CC BY 4.0, not checked |
| [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) | training | CC0 1.0 |
| Pictures made by people: [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA), [WaveUI](https://huggingface.co/datasets/agentsea/wave-ui-25k), [logos](https://huggingface.co/datasets/logo-wizard/modern-logo-dataset), [film posters](https://huggingface.co/datasets/skvarre/movie_posters-100k), [WikiArt](https://huggingface.co/datasets/huggan/wikiart), [AI2D](https://huggingface.co/datasets/lmms-lab/ai2d), [DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA), [InfographicVQA and Rico](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) | training; WikiArt also check | GPL 3.0, none, CC BY-NC 3.0, none, unknown, none, Apache 2.0, none |
| Pictures made by people: [ArxivCap](https://huggingface.co/datasets/MMInstruction/ArxivCap), [website screenshots](https://huggingface.co/datasets/Zexanima/website_screenshots_image_dataset), [ScreenSpot](https://huggingface.co/datasets/rootsautomation/ScreenSpot), [logos](https://huggingface.co/datasets/iamkaikai/amazing_logos_v4), [OCR-VQA](https://huggingface.co/datasets/howard-hou/OCR-VQA), [ScienceQA](https://huggingface.co/datasets/lmms-lab/ScienceQA) | check | CC BY 4.0, MIT, Apache 2.0, none, none, none |
| [Nano Banana Pro](https://huggingface.co/datasets/exdysa/nano-banana-pro-generated-1k-clone), [GPT Image 2 and photos](https://huggingface.co/datasets/Sarim-Hash/liars-dividend-GPT-image-2-photoreal), [Qwen-Image 2.1](https://huggingface.co/datasets/webshart/qwen-image-2.1-generated-images) | second check | MIT, none, "other" |
| [VizWiz](https://huggingface.co/datasets/rmysysv/vizwiz_vqa_images), [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k), [Unsplash](https://huggingface.co/datasets/devanshu125/unsplash-lite-small) | check | none |

## What has to be decided

1. **Tell the supervisor.** The project plan excludes tests across AI tools and deep-learning
   detectors, and it uses metadata only for checking the dataset. This model breaks all three rules, so
   it must stay a demo and not become a research result.
2. **Keep the model file private.** OpenFake and Tiny-GenImage allow only non-commercial use, and
   several sources state no licence.
