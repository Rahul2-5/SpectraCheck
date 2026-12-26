# Newer AI tools: a separate demo model

**An option in the demo since 25 December 2026, improved on 26 December at the user's request.** It
is not part of the research. The project plan excludes tests across AI tools and deep-learning
detectors, so this model must not be used in Phase 7 or in the final report without the supervisor's
consent.

## Why

The demo was tried with recent AI images and called many of them real. The reason: the project's
model has only ever seen images from Stable Diffusion v1.5. A first model for newer tools was better,
but it still called two of the user's own AI images real, with unsure scores. So it was improved:

1. **More of the newest tools.** 21,846 AI images and 15,174 photos in training instead of 13,969
   and 13,876.
2. **Smaller and compressed copies.** Both classes are also trained on copies like those from websites
   and chat apps.
3. **Notes in the file.** A mark of an AI tool or camera data in the metadata is one more factor.

The page also says **"Not sure"** for scores from 20% to 80% instead of naming a class.

## Result

Measured once, at the very end, on images that were not used for training or for choosing. Every image
went through the demo itself, exactly like an upload. "Model before" is the first model for newer
tools; on its own final check, with other images, the project's `r2_blocks` model found 23.3% of the
AI images.

| Check images | Images | New model | New model, picture only | Model before |
| --- | ---: | ---: | ---: | ---: |
| AI images, newest tools, new prompts (Rapidata) | 604 | 92.1% (90–94) | 91.2% | 61.3% |
| AI images from three other collections (Nano Banana Pro, GPT Image 2, Qwen-Image 2.1) | 490 | 90.2% (87–92) | 90.0% | 72.2% |
| AI images (OpenFake test) | 249 | 90.8% (86–94) | 88.4% | 86.7% |
| AI images from Reddit, mostly stills from AI videos (OpenFake) | 200 | 52.5% (46–59) | 52.5% | 64.0% |
| Real photos (OpenFake test) | 250 | 95.6% (92–98) | 94.4% | 94.8% |
| Real pictures from Reddit (OpenFake) | 127 | 92.1% (86–96) | 92.1% | 95.3% |
| Photos from one more collection | 100 | 92.0% (85–96) | 92.0% | 85.0% |
| Flickr photos (CommonCatalog) | 169 | 98.8% (96–100) | 98.8% | 98.2% |
| Everyday photos (Flickr30k) | 146 | 93.2% (88–96) | 93.2% | 86.3% |
| Large camera photos (Unsplash) | 148 | 99.3% (96–100) | 99.3% | 100.0% |
| Everyday photos taken by blind people (VizWiz) | 140 | 94.3% (89–97) | 94.3% | 95.0% |
| **All AI images** | 1,543 | **86.1%** (84–88) | 85.4% | 69.2% |
| **All real photos** | 1,080 | **95.4%** (94–96) | 95.1% | 94.1% |

In brackets: the 95% confidence interval for images like these. For other AI tools the uncertainty is
larger: counting tools instead of images, it is 87–95% for the 1,343 AI images that are not from Reddit
(91.1% found).

What the numbers mean:

- **Much better on the tools it has learned.** All 60 tools of the Rapidata images and the three tools of
  the second row were also in training, with other prompts or from another collection.
- **Hardly better on tools it has not learned.** The OpenFake test has 93 images from ten tools or
  versions without training images. The new model finds 89% of them (87% by the picture
  alone), the one before 86%. 36 of the 93 are from Illustrious, a relative of SDXL. A tool that is released tomorrow can be much harder.
- **Worse on Reddit:** 52.5% instead of 64.0%. These are mostly stills from AI videos.
  For 59% of them the page says "Not sure".
- **"Not sure" is the answer for 21% of the AI images and 9% of the photos.** 6% of the AI images
  are clearly called real and 2% of the photos are clearly called AI. The table counts a score above 50%
  as AI.
- The labels are those of the public collections. The demo refused 8 more images, because they are
  above its size limits.

These numbers are for one mix of images. With other tools or other kinds of photos they will differ.

## Notes in the file

`app/backend/file_notes.py` looks for a mark of an AI tool and for camera data. The weights and the
counts behind them are in `config_newer_tools.yaml`; they were set before the final check.

- **In the final check** 259 of the 1,543 AI images had a mark and 13 of the 1,080 photos had camera data. No image
  of the other class had it. The notes corrected 15 answers and made none wrong.
- **They help only with original files.** Websites and chat apps such as WhatsApp usually remove them.
  A missing note counts for neither side.
- **They are not proof.** Anybody can delete or add them. That is why camera data counts less than its
  numbers would allow.
- **File type and picture size are not used.** They would separate these collections well and say
  nothing about other images.

## Images that were changed afterwards

The images of the final check, saved again or made smaller with `scripts/recipe.py check`. Picture
only, because saving removes the notes.

| Version | AI found, new | Photos kept, new | AI found, before | Photos kept, before |
| --- | ---: | ---: | ---: | ---: |
| as uploaded | 85% | 95% | 69% | 94% |
| saved as JPEG, quality 90 | 79% | 95% | 68% | 96% |
| saved as JPEG, quality 80 | 77% | 95% | 59% | 95% |
| saved as WebP, quality 80 | 80% | 86% | 57% | 89% |
| like a chat app: at most 1,600 pixels, JPEG quality 75 | 71% | 92% | 50% | 92% |
| small chat copy: at most 960 pixels, JPEG quality 70 | 69% | 87% | 50% | 86% |
| website copy: at most 1,024 pixels, WebP quality 85 | 82% | 82% | 58% | 85% |
| shrunk to at most 1,024 pixels, not saved again | 82% | 90% | 62% | 87% |
| JPEG 85, cut by 1 to 15 pixels, JPEG 85 | 72% | 96% | 53% | 96% |
| like a screenshot: shrunk to 60–90% | 69% | 93% | 52% | 92% |

The original file still gives the best answer. **The weak point is WebP:** of the photos saved as WebP
or copied from a website, 14 to 18% are called AI, more than with the model before.

## Independent review

A separate agent tried to disprove the result. It got the same numbers and found no training image
among the check images. It also found a fault that this check cannot show, because the check has no
such pictures: **the model calls most charts, drawings and screenshots made by people AI** (44 of 48
simple charts and drawings; the model before: 3 of 48). Its training has many AI-made logos and
posters, but none made by people. This is being fixed; until then this model should not go to `main`.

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

Two more came up with the improved model:

4. **Unequal copies.** The web and chat copies could not be made for all older training images, and
   there were more of AI images than of photos. A model trained that way leaned towards AI for such
   copies. Now both classes count the same inside every kind of copy.
5. **Moved patches.** Moving the patches by 1 to 15 pixels changes the new model's average accuracy by
   +1.6 points for original files, -1.6 for JPEG and -3.5 for WebP (about 160 images per class from the
   images for choosing).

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
- It learned from 21,846 AI images from 41 families of AI tools and 15,174 real photos, each in up to
  five versions: 131 different tools and versions. For 10,534 older images only the first three
  versions exist, because the images were no longer on disk.
- Seven candidates were compared on 2,050 other images. Networks of twice the width were 0.1 points
  better there and kept fewer photos, so the size stayed the same.
- In the demo, the notes in the file are added to this score.

## Files

| File | Content |
| --- | --- |
| `training_images.csv.gz` | every training image: file hash, label, tool or photo source, place in the public dataset |
| `check_images.csv.gz` | the same for the final check, with the scores of both models, the score of the picture alone and the note found in the file |
| `first_check_images.csv.gz` | the final check of the first model (`score_new`) and `r2_blocks` (`score_main`). Many of these images were used for choosing this time. |
| `results.json` | the numbers behind the tables: `new`, `picture` (new model without the notes) and `before` |
| `scripts/` | download, measurements, training, check |
| [`config_newer_tools.yaml`](../../config_newer_tools.yaml) | the model's settings in the demo |
| [`model_record.json`](../../artifacts/newer_tools/model_record.json) | the model's hash, and everything the page says about it |

There are no images, measurements or models in Git. The model file is
`spectracheck_newer_tools_model_2.zip` (SHA-256 of the model:
`b5299905992c2664bf792dc498234e3c23453f1a437f3004a28810f615cdf327`). The first model's file does not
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
all. The third command takes about two hours on four processor cores, and training needs about 7 GB of
memory. The same images give the same measurements. A newly trained model is nearly, not exactly, the
same; here it would also learn from the copies that were missing this time. The demo accepts it only
after its hash has been written into `model_record.json`.

`scripts/check.py` sends images through the demo and saves its answers. It needs the model file in
its place, see below.

## Use it in the demo

Unpack `spectracheck_newer_tools_model_2.zip` in the project folder. It holds
`artifacts/newer_tools/models/frequency_model.joblib`. Then start the demo with the new model:

```bash
python scripts/run_demo.py --profile newer_tools
```

With this profile the page says that it is a separate demo model, how many tools it has learned and
where it is weak. Without `--profile` the demo still shows the project's own model. The freeze and
the test evaluation refuse the new profile.

## If someone continues

- **Both sets of check images are used up.** Choosing a changed model by these tables would make its
  result look better than it is. The next final check needs new images.
- **Most likely to help:** training images from tools that come out later, and stills from AI videos.
  The model learns the tools it is shown and little about others.
- **Photos saved as WebP** are the weak point on the other side. More kinds of photos in training helped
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
| [Nano Banana Pro](https://huggingface.co/datasets/exdysa/nano-banana-pro-generated-1k-clone), [GPT Image 2 and photos](https://huggingface.co/datasets/Sarim-Hash/liars-dividend-GPT-image-2-photoreal), [Qwen-Image 2.1](https://huggingface.co/datasets/webshart/qwen-image-2.1-generated-images) | check | MIT, none, "other" |
| [VizWiz](https://huggingface.co/datasets/rmysysv/vizwiz_vqa_images), [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k), [Unsplash](https://huggingface.co/datasets/devanshu125/unsplash-lite-small) | check | none |

## What has to be decided

1. **Tell the supervisor.** The project plan excludes tests across AI tools and deep-learning
   detectors, and it uses metadata only for checking the dataset. This model breaks all three rules, so
   it must stay a demo and not become a research result.
2. **Keep the model file private.** OpenFake and Tiny-GenImage allow only non-commercial use, and
   several sources state no licence.
