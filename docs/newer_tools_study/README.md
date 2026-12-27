# Newer AI tools: a separate demo model

**An option in the demo since 25 December 2026, improved on 26 and 27 December at the user's request.**
It is not part of the research. The project plan excludes tests across AI tools and deep-learning
detectors, so this model must not be used in Phase 7 or in the final report without the supervisor's
consent.

## Why

The project's model has only ever seen AI images from Stable Diffusion v1.5 and calls most images from
newer tools real. The separate model of 26 December was much better, but it had four weak points: logos
made by people, stills from AI videos, website copies of photos, and AI tools that it had not learned.
The user asked to improve these and to make the analysis faster. What changed on 27 December:

1. **More kinds of pictures.** 30,319 AI images in training instead of 21,846, and 29,008 real pictures
   instead of 16,694. New are stills from 24 AI video tools and from real videos, AI images and photos from
   Reddit, logos, book and album covers, posters, comics, memes, computer games and more photo sources.
2. **Networks that remember less.** The networks of 26 December knew many of their training images by heart.
   Now parts of them are left out at random while they learn, and four of each kind decide together.
3. **More kinds of copies.** Both classes are also trained on copies like those in a social network, and on
   enlarged, blurred, noisy and tilted ones.
4. **Faster.** An analysis takes 66 to 120 ms instead of 315 to 560 ms.

The page says **"Not sure"** for scores from 20% to 80% instead of naming a class.

## Result

Measured once, at the very end, on 2,888 new pictures that were not used for training or for choosing.
Every picture went through the demo itself, exactly like an upload.

| Check pictures | Pictures | New model | New model, picture only | Model of 26 December | Model of 25 December |
| --- | ---: | ---: | ---: | ---: | ---: |
| AI pictures, newest tools, new prompts (Rapidata) | 508 | 91.9% (89–94) | 89.6% | 90.7% | 59.1% |
| AI pictures (OpenFake test), tools it has learned | 203 | 90.6% (86–94) | 87.7% | 86.2% | 79.8% |
| AI pictures from tools it has not learned | 348 | 91.1% (88–94) | 90.5% | 87.9% | 83.3% |
| AI pictures from Reddit | 178 | 79.2% (73–84) | 79.2% | 77.5% | 71.9% |
| Stills from AI videos on Reddit | 187 | 78.1% (72–83) | 78.1% | 71.7% | 73.8% |
| Stills from videos of the newest AI video tools | 108 | 68.5% (59–76) | 68.5% | 63.0% | 63.0% |
| Everyday photos (Flickr30k) | 119 | 93.3% (87–97) | 93.3% | 93.3% | 88.2% |
| Large camera photos (Unsplash) | 113 | 100.0% (97–100) | 100.0% | 100.0% | 100.0% |
| Photos taken by blind people (VizWiz) | 116 | 96.6% (92–99) | 96.6% | 94.8% | 93.1% |
| Photos from Reddit | 149 | 93.3% (88–96) | 93.3% | 91.9% | 91.9% |
| Stills from real videos (YouTube and Reddit) | 230 | 58.7% (52–65) | 58.7% | 53.0% | 61.3% |
| Stills from home videos (Flickr, a collection it has not learned from) | 104 | 54.8% (45–64) | 54.8% | 59.6% | 61.5% |
| Made by people: logos (amazing_logos) | 100 | 82.0% (73–88) | 82.0% | 46.0% | 33.0% |
| Made by people: Turkish logos (TURPAT) | 81 | 90.1% (82–95) | 90.1% | 75.3% | 54.3% |
| Made by people: book covers | 80 | 82.5% (73–89) | 82.5% | 70.0% | 71.2% |
| Made by people: figures from research papers | 60 | 91.7% (82–96) | 91.7% | 90.0% | 86.7% |
| Made by people: website screenshots | 58 | 98.3% (91–100) | 98.3% | 100.0% | 98.3% |
| Made by people: desktop and phone screens | 39 | 89.7% (76–96) | 89.7% | 84.6% | 84.6% |
| Made by people: school pictures | 47 | 97.9% (89–100) | 97.9% | 97.9% | 76.6% |
| Made by people: paintings | 60 | 90.0% (80–95) | 90.0% | 98.3% | 88.3% |
| **All AI pictures** | 1,532 | **86.7%** (85–88) | 85.4% | 83.7% | 70.9% |
| **All photos** | 497 | **95.6%** (93–97) | 95.6% | 94.8% | 93.2% |
| **All stills from real videos** | 334 | **57.5%** (52–63) | 57.5% | 55.1% | 61.4% |
| **All real photos and video stills** | 831 | **80.3%** (77–83) | 80.3% | 78.8% | 80.4% |
| **All other pictures made by people** | 525 | **89.1%** (86–92) | 89.1% | 78.7% | 69.5% |

In brackets: the 95% confidence interval for pictures like these. The real uncertainty is larger: the
Rapidata images come from only 118 prompts, and for other AI tools the numbers will differ.

What the numbers mean:

- **Logos made by people** gained most: 86% of 181 are right instead of 59%. 8% are clearly called AI
  instead of 32%.
- **Stills from AI videos:** 75% of 295 are found instead of 69%. For 67% of them the page says "Not sure".
- **AI tools that it has not learned:** 91% of 348 pictures from nine tools are found instead of 88%, and
  90.5% instead of 86.2% by the picture alone. The tools differ a lot: Recraft 3 is found in 56%, Krea 2 in
  84%, the others in 94% to 100%. Tools that come out later can be harder.
- **Photos:** 96% are right, before 95%. That is no real difference. For photos copied from websites see
  "Pictures that were changed afterwards".
- **Stills from real videos are the weakest point now:** 43% get an AI score above 50%, before 45%. For 72%
  the page says "Not sure"; 6% are clearly called AI instead of 15%. On home videos, a collection that it has
  not learned from, it is 55% right instead of 60%.
- **Other pictures made by people:** 89% are right instead of 79%. Paintings got worse: 54 instead of 59
  of 60 are right.
- **"Not sure"** is the answer for 29% of the AI pictures, 13% of the photos and 15% of the other pictures
  made by people. 4%, 2% and 5% are clearly wrong. The table counts a score above 50% as AI.
- **The user's own two AI images** of 26 December get 99.5% and 75%. For the second the page now says "Not
  sure"; with the model before it was 87%.
- The labels are those of the public collections. The demo refused 27 more pictures, because they are above
  its size limits. Two website screenshots were left out before the check, because they were also in training
  as another file type. The rows "All photos" and "All stills from real videos" were added after the check;
  before it, only their sum was planned.

These numbers are for one mix of pictures. With other tools or other kinds of pictures they will differ.

## Notes in the file

`app/backend/file_notes.py` looks for a mark of an AI tool and for camera data. The weights and the
counts behind them are in `config_newer_tools.yaml`; they were set before the check.

- **In the check** 265 of the 1,532 AI pictures had a mark, and none of the 1,356 real ones. No picture had camera
  data. The notes corrected 20 answers and made none wrong.
- **They help only with original files.** Websites and chat apps such as WhatsApp usually remove them.
  A missing note counts for neither side.
- **They are not proof.** Anybody can delete or add them. That is why camera data counts less than its
  numbers would allow.
- **File type and picture size are not used.** They would separate these collections well and say
  nothing about other images.

## Pictures that were changed afterwards

The pictures of the check, saved again or changed with `scripts/recipe.py`. Picture only, because saving
removes the notes. In brackets: the model of 26 December.

| Version | AI pictures found | Photos kept | Stills from real videos kept | Other pictures by people kept |
| --- | ---: | ---: | ---: | ---: |
| as uploaded | 85% (82%) | 96% (95%) | 58% (55%) | 89% (79%) |
| JPEG 90 | 82% (77%) | 95% (94%) | 58% (58%) | 90% (80%) |
| JPEG 80 | 81% (76%) | 96% (94%) | 58% (58%) | 91% (82%) |
| WebP 80 | 84% (78%) | 82% (78%) | 53% (67%) | 87% (75%) |
| like a chat app, at most 1,600 pixels, JPEG 75 | 76% (74%) | 91% (90%) | 64% (58%) | 92% (83%) |
| small chat copy, at most 960 pixels, JPEG 70 | 80% (76%) | 81% (80%) | 54% (57%) | 90% (80%) |
| website copy, at most 1,024 pixels, WebP 85 | 83% (79%) | 78% (75%) | 54% (61%) | 86% (73%) |
| like in a social network, at most 1,080 pixels, sharpened, JPEG 80 | 80% (74%) | 85% (83%) | 56% (59%) | 90% (81%) |
| at most 1,024 pixels, not saved again | 81% (77%) | 84% (84%) | 52% (46%) | 87% (75%) |
| JPEG 85, cut by 1 to 15 pixels, JPEG 85 | 76% (69%) | 97% (97%) | 67% (71%) | 92% (84%) |
| like a screenshot, shrunk to 60-90% | 78% (74%) | 93% (93%) | 57% (50%) | 85% (72%) |
| at most 1,024 pixels, then enlarged by half, like a screenshot on a sharp screen | 66% (18%) | 78% (97%) | 42% (67%) | 96% (98%) |
| at most 1,024 pixels, slightly blurred | 77% (58%) | 61% (74%) | 35% (51%) | 91% (79%) |

- **More AI pictures are found in every kind of copy** than with the model of 26 December, by 2 to 7 points in
  most. Besides enlarged ones, the hardest are copies from a chat app and copies that were cut and saved twice:
  76% each.
- **Website copies of photos** are kept in 78% instead of 75%. That can be chance (p = 0.07). Large photos are
  the problem: of those above 1,700 pixels 66% are kept (before 62%), of smaller ones 90% (before 88%).
- **Stills from real videos** saved as WebP are kept less often than before: 53% instead of 67%.
- **Enlarged and blurred pictures: a trade.** 66% instead of 18% of the enlarged AI pictures are found and 77%
  instead of 58% of the blurred ones. In exchange, photos changed in the same way are kept in 78% instead of
  97% and in 61% instead of 74%.
- **Very small copies are unreliable.** On the images for choosing, shrunk to 512 pixels on the shortest side
  and saved as JPEG, 67% of the AI images are found and 85% of the photos kept, with 384 pixels 55% and 82%.

## Independent review

An independent agent tried to disprove a first candidate of this model with its own pictures and tests. Its
main finding: the candidate missed most AI pictures that are shown enlarged, as in a screenshot from a sharp
screen. So enlarged, blurred, noisy and tilted copies were added to the training. Then all its tests were run
again with the final model. Numbers of right answers:

| Test of the reviewer | Pictures | 26 December | First candidate | Final model |
| --- | ---: | ---: | ---: | ---: |
| AI pictures as they are | 80 | 64 | 74 | 74 |
| the same, enlarged by half | 80 | 18 | 25 | 46 |
| the same, enlarged to double size | 80 | 10 | 12 | 47 |
| the same, blurred by one pixel | 80 | 47 | 55 | 67 |
| AI pictures in a browser window on a sharp screen | 60 | 22 | 23 | 37 |
| Photos as they are | 80 | 77 | 76 | 77 |
| the same, enlarged by half | 80 | 79 | 79 | 71 |
| the same, enlarged to double size | 80 | 78 | 75 | 68 |
| the same, blurred by one pixel | 80 | 70 | 66 | 66 |
| Photos in a browser window on a sharp screen | 60 | 55 | 59 | 54 |
| Charts, logos, slides, screenshots and drawings made by the reviewer | 369 | 270 | 342 | 341 |

- **Still weak:** graphics made from photos, such as posters and collages (9 of 25 called AI), and drawings
  that look like pencil sketches (3 of 4).
- **Size and file type** can separate AI pictures from photos in public collections. On about 100 AI pictures and
  80 photos of equal size and file type the reviewer saw no clear gain. A larger test with 1,029 AI pictures
  and 650 photos and stills, all cut to 512 x 512 pixels and saved alike, shows one: on average 85.3% right
  instead of 83.1% as JPEG and 83.5% instead of 79.9% as WebP. These were images for choosing.
- **A mistake in the check of 26 December.** 8 of its 520 pictures made by people were also in that model's
  training, saved as another file type. All 8 were right. Without them that model keeps 82.8% of these pictures
  instead of the reported 83.1%.

## Traps on the way

A model finds every shortcut that the images offer. Check any new model for these:

1. **File type.** Photos are JPEG files, AI images are often PNG files. A first model had also learned
   "WebP means AI": it called 31% of real photos AI as soon as they were saved as WebP. Now both
   classes are trained on the same kinds of re-saved copies.
2. **Position of the patches.** JPEG and WebP store a picture in blocks of 8 and 16 pixels. AI images
   have even sizes, so the patches at their quarter points start exactly on a block; in most photos
   they don't. A model used this: with patches moved by a few pixels it found only 43% instead of 89%
   of the AI images saved as JPEG. Now every patch starts on a block, and part of the training copies are
   moved at random. Moving the patches changes this model's average accuracy by 0.6 points or less
   (about 160 images per class from the images for choosing).
3. **Kinds of photos.** Trained only with stock photos and website images, a model called 72% of the
   project's own small photos AI. Now more than a dozen photo sources take part.
4. **Unequal copies.** Some copies could not be made for older training images, because the images were
   gone, and there were more of AI images than of photos. A model trained that way leaned towards AI for
   such copies. Now both classes count the same inside every kind of copy.
5. **Kinds of pictures.** If only AI images show logos and charts, the model learns "flat picture means
   AI". The first version of 26 December did: it called 44 of 48 charts and drawings made by people AI.
   The same holds for video stills: both classes need them.
6. **Copies that are missing in training.** No training copy was ever enlarged, so the model took the
   missing fine detail of an enlarged picture for a sign of a photo. See "Independent review".
7. **Remembering.** The networks of 26 December were right on 98.9% of their own training images and on
   92.7% of similar images that they had not seen; for shrunk copies it was 94.4% and 80.4%. So the
   number for training images says little.

The project's `r2_blocks` model was checked for the second trap, too. Moving its patches by a few pixels
changes its average accuracy on 200 of the project's validation images per class by 0.5 to 1 point for
original and JPEG files and by 3 points for WebP files.

## How the model works

- Five 256 x 256 patches per image, each treated by the project's `preprocess_image`.
- The same 586 frequency features per patch as in `config_r2_blocks.yaml`.
- Two teams of four small neural networks on these features give a score: one team judges each patch,
  the other the mean and the spread of all five patches. A third, very small model turns both scores
  into a probability. The networks of a team differ in their random start and order only, and their
  mean score counts. Each team is stored as one network, so the demo uses it like a single one.
- While the networks learn, one fifth of the units in the first team and half of them in the second are
  left out at random in every step. That keeps them from remembering single images.
- Models of the same kind as the project's SVM were tried first. On validation images they were
  right about 3 points less often, and more training images did not help them.
- The project plan excludes deep-learning detectors. These networks have two hidden layers and see
  only the 586 frequency values of a patch, never the picture. It is still one more reason to keep
  this model out of the research.
- It learned from 30,319 AI images from 66 families of AI tools and 29,008 real pictures, among them
  4,648 drawings, logos, charts and screenshots made by people. Each takes part in up to seven versions: as it is,
  saved again, shrunk, and like copies from a website, a chat app, a social network and an editing program.
  About 4,200 older images have fewer versions, because the images were gone, and the version from an
  editing program (enlarged, blurred, noisy or tilted) exists for 29,512 images.
- In the demo, the notes in the file are added to this score.

## Files

| File | Content |
| --- | --- |
| `training_images.csv.gz` | every training image: file hash, label, tool or photo source, place in the public dataset |
| `check_images.csv.gz` | the same for the final check, with the scores of all three models, the score of the picture alone and the note found in the file |
| `earlier_check_images.csv.gz` | the images of the three earlier checks. They are used up; many were used for choosing this time. |
| `results.json` | the numbers behind the tables: `new`, `picture` (new model without the notes), `present` (model of 26 December) and `main` (model of 25 December) |
| `scripts/` | download, video stills, measurements, training, check |
| [`config_newer_tools.yaml`](../../config_newer_tools.yaml) | the model's settings in the demo |
| [`model_record.json`](../../artifacts/newer_tools/model_record.json) | the model's hash, and everything the page says about it |

There are no images, measurements or models in Git. The model file is
`spectracheck_newer_tools_model_3.zip` (SHA-256 of the model: `4f9249f1fcef380531e16934c50ea85b282583e5d4c9217cd34dbad1f6fc6d51`).
The files of the earlier models do not fit any more; the demo refuses them.

## Repeat it

From this folder, with the project installed as in `CLAUDE.md`. IMAGES and FEATURES are folders
outside the project, about 60 GB and 5 GB. DATA is the project's data folder `aidetect/r2/data`. The
stills from videos need one more package, `pip install av==19.1.0`; the demo does not.

```bash
python scripts/collect.py IMAGES
python scripts/collect.py --project DATA IMAGES/project
python scripts/recipe.py train FEATURES/all IMAGES/*/
python scripts/train.py frequency_model.joblib FEATURES/all
```

The first command downloads from Hugging Face and Google's public storage, without an account or cost,
and compares every image with its recorded hash. Stills from videos are the exception: about half of them
come from a newly encoded copy, which can differ slightly. In a trial with six videos five stills had the
same bytes again and one differed invisibly. The command was tried with a few images per source, not with
all. The third command takes about four hours on four processor cores, the training about 25 minutes. The same
images give the same measurements. A newly trained model is nearly, not exactly, the same; here it would
also learn from the copies that were missing this time. The demo accepts it only after its hash has been
written into `model_record.json`.

`scripts/check.py` sends images through the demo and saves its answers. It needs the model file in
its place, see below.

## Use it in the demo

Since 27 December an analysis takes 66 to 120 ms instead of 315 to 560 ms (pictures of 1 to 12 million
pixels, both versions measured on the same machine). For this profile the demo measures patches with
[`app/backend/fast_features.py`](../../app/backend/fast_features.py); its tests compare it with the project's
own code. The default profile `r2_blocks` got faster, too: 102 ms of processor time instead of 299 ms for
a PNG of 1024 x 1024 pixels, with the same scores.

Unpack `spectracheck_newer_tools_model_3.zip` in the project folder. It holds
`artifacts/newer_tools/models/frequency_model.joblib`. Then start the demo with the new model:

```bash
python scripts/run_demo.py --profile newer_tools
```

With this profile the page says that it is a separate demo model, how many tools it has learned and
where it is weak. Without `--profile` the demo still shows the project's own model. The freeze and
the test evaluation refuse the new profile.

## If someone continues

- **All four sets of check images are used up.** Choosing a changed model by these tables would make
  its result look better than it is. The next final check needs new images.
- **Weakest now:** stills from real videos, website copies of large photos, and photos that were enlarged or
  blurred. More weight for such copies did not help large photos in a trial.
- **Most likely to help:** training images from tools that come out later, and real video stills from other
  sources than the present three.
- **Tried without a clear gain:** wider networks, 13 instead of 5 patches, and more values for the last small
  model that makes one probability from both scores.
- **The working notes** of this version, the helper scripts and the lists of the pictures for choosing are in the
  Git history: folder `docs/checkpoint/` at commit `e598ca4`.

## Data sources

| Source | Used for | Licence stated there |
| --- | --- | --- |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake), with its pictures from Reddit | training, choosing and check | CC BY-NC 4.0 |
| The project's Tiny-GenImage training images | training | CC BY-NC-SA 4.0 |
| [Rapidata benchmark](https://huggingface.co/datasets/Rapidata/text-to-image-human-feedback-benchmark) | training and check, other prompts | CC BY 4.0 |
| [Community Forensics](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval): commercial AI tools, LAION pictures, RAISE camera originals | training | CC BY-NC-SA 4.0 |
| [Large AI pictures (gasstation)](https://huggingface.co/datasets/gasstation/gs-images-v4) | training | none |
| Photos: [Open Images](https://huggingface.co/datasets/finedet/openimages), [SUN397](https://huggingface.co/datasets/1aurent/SUN397), [SPAQ phone photos](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets), [CommonCatalog, Flickr photos](https://huggingface.co/datasets/common-canvas/commoncatalog-cc-by) | training | CC BY 4.0, none, CC BY-SA 4.0 (SPAQ's own terms were not checked), CC BY 4.0 |
| Newer AI tools: [FLUX.2 klein](https://huggingface.co/datasets/agentlans/FLUX.2-klein-4B-stock-photos), [Z-Image Turbo](https://huggingface.co/datasets/lrzjason/ZImageTurboGen), [three tools](https://huggingface.co/datasets/ANWERFATEHY/768px-AI-generated-images), [FLUX.2](https://huggingface.co/datasets/FredyRivera-dev/Flux2-Image), [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) | training | CC0 1.0, Apache 2.0, Apache 2.0, Apache 2.0, CC0 1.0 |
| Photos of an earlier check: [COCO](https://huggingface.co/datasets/detection-datasets/coco), [Food-101](https://huggingface.co/datasets/ethz/food101), [Oxford pets](https://huggingface.co/datasets/timm/oxford-iiit-pet), [Flickr2K](https://huggingface.co/datasets/yangtao9009/Flickr2K), [DOCCI](https://huggingface.co/datasets/google/docci), [HDR+](https://hdrplusdata.org/dataset.html) | training | none, unknown, CC BY-SA 4.0, Apache 2.0, CC BY 4.0, not checked |
| Videos made by AI: [13 tools (Rapidata)](https://huggingface.co/datasets/Rapidata/text-2-video-human-preferences-moonvalley-marey), [Veo 3.1 (Rapidata)](https://huggingface.co/datasets/Rapidata/text-2-video-human-preferences-veo3.1), [Sora 2 and others](https://huggingface.co/datasets/YF789/sora2), [DeepAction](https://huggingface.co/datasets/faridlab/deepaction_v1) | training | Apache 2.0, Apache 2.0, none, none |
| Real videos: [Mixkit](https://huggingface.co/datasets/FastVideo/Mixkit-Src), [Pexels](https://huggingface.co/datasets/minh132/pexels-videos), [YouTube (Video-MME)](https://huggingface.co/datasets/VLM2Vec/videomme-rawvideo) | training; YouTube also choosing and check, other videos | none |
| Made by people, 26 December: [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA), [WaveUI](https://huggingface.co/datasets/agentsea/wave-ui-25k), [logos](https://huggingface.co/datasets/logo-wizard/modern-logo-dataset), [film posters](https://huggingface.co/datasets/skvarre/movie_posters-100k), [WikiArt](https://huggingface.co/datasets/huggan/wikiart), [AI2D](https://huggingface.co/datasets/lmms-lab/ai2d), [DocVQA](https://huggingface.co/datasets/lmms-lab/DocVQA), [InfographicVQA and Rico](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) | training; WikiArt also check | GPL 3.0, none, CC BY-NC 3.0, none, unknown, none, Apache 2.0, none |
| Made by people, new: [company logos](https://huggingface.co/datasets/tzvc/organization-logos), [book covers](https://huggingface.co/datasets/tomaviktor/amazon-book-cover), [album covers](https://huggingface.co/datasets/eong/20k-Album-Covers-within-20-Genres), [memes](https://huggingface.co/datasets/Lautarosuarez/photo-memes-reddit), [television cartoons](https://huggingface.co/datasets/Norod78/cartoon-blip-captions), [computer games](https://huggingface.co/datasets/Bingsu/Gameplay_Images), [vector drawings](https://huggingface.co/datasets/OmniSVG/MMSVG-Illustration), [comics](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset), [old prints](https://huggingface.co/datasets/NationalLibraryOfScotland/nls_chapbook_illustrations) | training | none, none, none, none, CC BY-NC-SA 4.0, CC BY 4.0, CC BY-NC-SA 4.0, none, "other" |
| Drawn by AI: [logos](https://huggingface.co/datasets/prikshitG/GeneratedLogos), [cartoons](https://huggingface.co/datasets/anokimchen/Cartoon_illustrations_i2i_1024x1024), three sets of GPT Image styles ([one](https://huggingface.co/datasets/neonforestmist/GPT_Glass_Art_Style_Images), [two](https://huggingface.co/datasets/neonforestmist/GPT_Photoreal_3D_Anime_Style_Images), [three](https://huggingface.co/datasets/neonforestmist/GPT_Watercolor_Anime_Style_Images)), [album covers](https://huggingface.co/datasets/takara-ai/arubamu_no_kaba_album_covers) | training | none, Apache 2.0, Apache 2.0, CC BY 4.0 |
| Only for choosing: [logos (OSLD)](https://huggingface.co/datasets/VieVie31/OSLD-logo-images), [football clubs](https://huggingface.co/datasets/dezzman/football_clubs_logos), [rock album covers](https://huggingface.co/datasets/kramp/album-covers-rock-metal-blip), [Persian book covers](https://huggingface.co/datasets/shenasa/bookroom-persian-book-covers-and-titles) | choosing | none, CC BY 4.0, none, none |
| Made by people: [ArxivCap](https://huggingface.co/datasets/MMInstruction/ArxivCap), [website screenshots](https://huggingface.co/datasets/Zexanima/website_screenshots_image_dataset), [ScreenSpot](https://huggingface.co/datasets/rootsautomation/ScreenSpot), [logos](https://huggingface.co/datasets/iamkaikai/amazing_logos_v4), [Turkish logos (TURPAT)](https://huggingface.co/datasets/BILGEM-AI/TURPAT-Logo-3K), [OCR-VQA](https://huggingface.co/datasets/howard-hou/OCR-VQA), [ScienceQA](https://huggingface.co/datasets/lmms-lab/ScienceQA) | check | CC BY 4.0, MIT, Apache 2.0, none, none, none, none |
| Photos and home videos: [VizWiz](https://huggingface.co/datasets/rmysysv/vizwiz_vqa_images), [Flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k), [Unsplash](https://huggingface.co/datasets/devanshu125/unsplash-lite-small), [NExT-QA](https://huggingface.co/datasets/lmms-lab/NExTQA) | check | none |
| New AI tools: [videos (gasstation)](https://huggingface.co/datasets/gasstation/gs-videos-v4), [Krea 2](https://huggingface.co/datasets/Merserk/Krea-2-Turbo-Checkpoint-Format-Benchmark) | check | none, CC BY 4.0 |

## What has to be decided

1. **Tell the supervisor.** The project plan excludes tests across AI tools and deep-learning
   detectors, and it uses metadata only for checking the dataset. This model breaks all three rules, so
   it must stay a demo and not become a research result.
2. **Keep the model file private.** OpenFake, Community Forensics and Tiny-GenImage allow only
   non-commercial use, and several sources state no licence.
