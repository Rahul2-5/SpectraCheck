# Newer AI tools: a separate demo model

**Status since 25 December 2026: an option in the demo, approved by the user.** It is not part of the
research. The project plan excludes tests across AI tools and deep-learning detectors, so this model
must not be used in Phase 7 or in the final report without the supervisor's consent.

## Why

The demo was tried with recent AI images and called many of them real. The reason: the project's
model has only ever seen images from Stable Diffusion v1.5. On its own dataset it is right for
97.47% of the validation images. On images from newer tools it finds about one in four.

## Result

Measured once, at the very end, on images that were not used for training. They come from the same
public collections as earlier trial checks, but they are other images; only one photo had been in an
earlier trial. Every image went through the demo itself, exactly like an upload.

| Check images | Images | New model | Project's model (`r2_blocks`) |
| --- | ---: | ---: | ---: |
| AI images, newest tools (Rapidata) | 665 | 58.8% (55–62) | 26.5% |
| AI images, tool versions not used in training (OpenFake test) | 520 | 85.8% (83–89) | 28.5% |
| AI images from Reddit, mostly stills from AI videos (OpenFake) | 501 | 67.5% (63–71) | 13.8% |
| Real photos (OpenFake test) | 556 | 94.4% (92–96) | 92.3% |
| Real pictures from Reddit (OpenFake) | 106 | 91.5% (85–95) | 78.3% |
| Everyday photos taken by blind people (VizWiz) | 158 | 95.6% (91–98) | 92.4% |
| Everyday photos (Flickr30k) | 156 | 92.3% (87–96) | 98.1% |
| Large camera photos (Unsplash) | 154 | 98.1% (94–99) | 86.4% |
| The last three kinds, at most 1,200 pixels, saved as WebP | 474 | 91.8% (89–94) | 89.9% |
| **All AI images** | 1,686 | **69.7%** (67–72) | 23.3% |
| **All real photos** (without the WebP copies) | 1,130 | **94.5%** (93–96) | 91.0% |

In brackets: the 95% confidence interval for images like these. For other AI tools the uncertainty is
larger; counting tools instead of images, it is 64–75% for all AI images.

What the numbers mean:

- **It is much better than the project's model on newer tools, but not reliable.** It still misses
  30% of the AI images.
- **The very newest tools are the weak point.** 8 of the 61 Rapidata tools were also in the training
  set, and the model finds 81% of their images. It finds 55% of the images from the other 53.
  Weakest: Seedream 5.5, Qwen-Image 2.1, Ideogram 4.0 and Grok Imagine Image 2.0. With only 6 to 13
  images per tool and 26 different prompts, the order can change.
- **The page says "unsure" for scores from 20% to 80%.** That happens for 43% of the AI images and 13%
  of the photos. With a clear score, the answer is right for 80% of the AI images and 98% of the photos.
  So 12% of all AI images are clearly called real, and 2% of all photos are clearly called AI.
- **"Not used in training" means this version of the tool.** The training set often has an earlier
  one, for example Midjourney 6 but not Midjourney 7.
- **Reddit:** OpenFake marks 446 of the 501 AI images as video, so they are stills. Of the 106 real
  pictures, 15 are stills from videos, and 5 of those 15 were called AI.
- **Photos:** only ImageNet was also a source of training photos. It gives 373 of the 556 OpenFake
  test photos.
- The labels are those of the public collections. 80 random images were looked at, and their labels
  are plausible.
- The demo refused 24 more images, because they are above its size limits. Both models have the same
  limits.

These numbers are for one mix of images. With other tools or other kinds of photos they will differ.

## Images that were changed afterwards

The same 700 AI images and 700 photos of the final check, saved again or made smaller. The reviewer
(see below) measured this with its own script; `scripts/recipe.py check` makes similar copies.

| Version | AI images found | Photos kept |
| --- | ---: | ---: |
| as uploaded | 69% | 95% |
| saved as JPEG, quality 85 | 62% | 95% |
| saved as WebP, quality 80 | 58% | 93% |
| saved as JPEG twice, quality 85 and 75 | 45% | 95% |
| like a chat app: at most 1,600 pixels, JPEG quality 75 | 50% | 92% |
| shrunk to 75% | 48% | 94% |
| shrunk to 512 pixels | 46% | 87% |

So the original file gives the best answer. A picture from a chat, or a small copy from a website, is
much harder.

## Independent review

A separate agent tried to disprove the result. It had not taken part in making the model.

- **It holds.** 60 scores computed with the project's own functions are the same, and all answers and
  the table were reproduced. No training image and no near copy of one is among the check images.
- **Picture size** alone separates the check images even better than the model (97% against 82%),
  because AI tools use fixed sizes. The model never receives the size. Pictures cut to odd sizes got
  nearly the same answers as pictures cut to even sizes.
- **Small cuts.** Of 100 photos, 98 were kept. Cut down to 638 x 427 pixels, 87 were kept.
- **Position.** Cutting 1 to 15 pixels off the edge lowers the average accuracy by 1 to 1.6 points.
  It is more for VizWiz: 90% of the photos kept instead of 96%.

It also found mistakes in an earlier version of this text. They are corrected here.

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
- It learned from 13,969 AI images from 24 families of AI tools and 13,876 real photos, each in
  three versions. The training list has 73 model names, because it counts every version and variant.

## Files

| File | Content |
| --- | --- |
| `training_images.csv.gz` | every training image: file hash, label, tool or photo source, place in the public dataset |
| `check_images.csv.gz` | the same for the final check, with the scores of both models; photos have their original names instead of a hash |
| `results.json` | the numbers behind the tables. Here and in the list above, `new` is this model and `main` is `r2_blocks`. |
| `scripts/` | download, measurements, training, check |
| [`config_newer_tools.yaml`](../../config_newer_tools.yaml) | the model's settings in the demo |
| [`model_record.json`](../../artifacts/newer_tools/model_record.json) | the model's hash, and everything the page says about it |

There are no images, measurements or models in Git. The model file is `spectracheck_newer_tools_model.zip`
(SHA-256 of the model: `d4bf740d4391c687afb6f698c576164bdf5d24e3d6b63e055af7409bdbcc2638`).

## Repeat it

From this folder, with the project installed as in `CLAUDE.md`. IMAGES and FEATURES are folders
outside the project, about 25 GB and 1 GB. DATA is the project's data folder `aidetect/r2/data`.

```bash
python scripts/collect.py IMAGES
python scripts/collect.py --project DATA IMAGES/project
python scripts/recipe.py train FEATURES/all IMAGES/openfake IMAGES/openimages IMAGES/sun397 IMAGES/spaq IMAGES/project
python scripts/train.py frequency_model.joblib FEATURES/all
```

The first command downloads from Hugging Face, without an account or cost, and compares every image
with its recorded hash. It was tried with 30 images per source, not with all. The third command
takes about an hour on four processor cores. The same images give the same measurements. A newly
trained model is nearly, not exactly, the same. The demo accepts it only after its hash has been
written into `model_record.json`.

`scripts/check.py` sends images through the demo and saves its answers. It needs the model file in
its place, see below.

## Use it in the demo

Unpack `spectracheck_newer_tools_model.zip` in the project folder. It holds
`artifacts/newer_tools/models/frequency_model.joblib`. Then start the demo with the new model:

```bash
python scripts/run_demo.py --profile newer_tools
```

With this profile the page says that it is a separate demo model, how many tools it has learned and
where it is weak. Without `--profile` the demo still shows the project's own model. The freeze and
the test evaluation refuse the new profile.

## If someone continues

- **These check images are used up.** Choosing a changed model by this table would make its result
  look better than it is. The next final check needs new images.
- **Most likely to help:** training images from the newest tools. This was tried on 1,230 older trial
  images from the 61 Rapidata tools, not on the check images above. Models that also learned from 820
  of them found 78% of the others instead of 63%, always for other prompts.
- **Not solved in that test:** Rapidata's images are mostly WebP files. The same models kept only 87%
  instead of 92% of the photos saved as WebP. A new model needs WebP copies of photos, too.
- **Shrunk and strongly compressed AI images** are the other weak point. More copies of these kinds
  in training were not tried.
- **Tried on validation images, with about 1 point more at best:** wider networks, several networks
  together, and 13 instead of 5 patches per image.

## Data sources

| Source | Used for | Licence stated there |
| --- | --- | --- |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) | training and check | CC BY-NC 4.0 |
| The project's Tiny-GenImage training images | training | CC BY-NC-SA 4.0 |
| [Open Images](https://huggingface.co/datasets/finedet/openimages) | training | CC BY 4.0 |
| [SUN397](https://huggingface.co/datasets/1aurent/SUN397) | training | none |
| [SPAQ phone photos](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets) | training | CC BY-SA 4.0; SPAQ's own terms were not checked |
| [Rapidata benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) | check | CC BY 4.0 |
| [VizWiz](https://huggingface.co/datasets/rmysysv/vizwiz_vqa_images), [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k), [Unsplash](https://huggingface.co/datasets/devanshu125/unsplash-lite-small) | check | none |

## What has to be decided

1. **May the demo offer this model?** That is the user's decision, together with the team. Until
   then nothing in the demo changes.
2. **Tell the supervisor.** The project plan excludes tests across AI tools and deep-learning
   detectors. This model breaks both rules, so it must stay a demo and not become a research result.
3. **Keep the model file private.** OpenFake and Tiny-GenImage allow only non-commercial use, and
   SUN397 states no licence.
