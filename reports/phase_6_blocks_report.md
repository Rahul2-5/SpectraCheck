# Phase 6 report: more accurate profile (`r2_blocks`)

25 December 2026. The user asked to check the accuracy scores, make the model more
accurate and make sure it does what it is made for.

**Result:** the new frequency SVM classifies **97.47%** of the validation images correctly
(731 of 750, 95% interval 96.1% to 98.5%). The recorded model gets 80.67% (605 of 750) on the same
images. The new model fixes 130 of its 145 mistakes and makes 4 new ones. On
images from other places it is good with ordinary photos, but it still calls many full-size
phone and camera photos AI-generated. It also misses most AI images that were resized.

These are validation scores. No test image, test feature, freeze or evaluation was used,
and team and supervisor approval are pending.

## Are the recorded scores right?

Yes. The dataset was downloaded again from its public source at the recorded
revision. The rebuilt manifest and split have the recorded hashes. Training the
recorded settings on these images, with the changed code, gives a frequency SVM with
the recorded scores: 80.67% validation accuracy, ROC-AUC 0.8831 and Brier score
0.1356.

The recorded model does not rely on the file type either. It finds 80.8% of the AI
images as they are and 82.9% after they are saved like a photo.

## What limited the model

One spectrum of the whole 256x256 patch mostly describes the picture itself. Stable
Diffusion v1.5 builds its images from cells of 8x8 pixels, which leaves weak regular
traces. They show up when the spectra of many small blocks are averaged.

## What changed

- **Averaged block spectra.** The patch is cut into half-overlapping blocks of 8, 16
  and 32 pixels. The mean and the spread of their FFT log power add 518 values to
  the 68 recorded ones, so the frequency models use 586.
- **Re-saved training copies.** Every real photo in the dataset is a JPEG and every
  AI image is a PNG. Each training image of both classes therefore gets two extra
  copies: one saved like a random real training photo, one at the lower quality
  that websites use.
- **Extra patches from large images.** The preprocessing keeps one 256x256 patch, and
  only 97 of the 1,750 real training photos are large enough to hold four. A model
  trained without this step therefore called 39% of 150 large camera photos from another
  dataset AI-generated. Training now adds 1,750 random patches per class, spread evenly over
  the training images that hold at least four. Half of them are saved like a website
  image.

Copies and patches stay in the same fold as their original. The pixel models get the
same ones.

The images, the split, the 3 folds, seed 42, the 10 candidates per model, the search
ranges and the six models are unchanged. Validation still chooses `r0` and `k_mad`
(again 120 and 5) and the primary model.

## Validation results

| Model | Cross-validation (mean ± SD) | Validation accuracy | ROC-AUC | Brier score | Recorded run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frequency SVM | 96.69% ± 0.28 | 97.47% | 0.9975 | 0.0212 | 80.67% |
| Frequency Random Forest | 89.97% ± 0.92 | 91.33% | 0.9732 | 0.0919 | 76.80% |
| Frequency XGBoost | 96.14% ± 0.24 | 96.80% | 0.9965 | 0.0255 | 78.93% |
| Pixel SVM | 64.17% ± 1.00 | 65.47% | 0.7279 | 0.2114 | 66.00% |
| Pixel Random Forest | 67.91% ± 0.79 | 68.67% | 0.7539 | 0.2078 | 66.67% |
| Pixel XGBoost | 68.83% ± 0.53 | 69.33% | 0.7708 | 0.1962 | 67.33% |

Primary model: **frequency_svm**, chosen by validation accuracy as before.

- The pixel models were trained on the same copies and patches and reach only 65.47% to
  69.33%.
- In both tree models, 11 of the 15 most important features are block-spectrum values
  (`reports/r2_blocks/figures/`). A name like `block08_mean_03_00` stands for blocks of 8
  pixels, the mean, and the smooth pattern number 3 down and 0 across.

### What each part adds

The same frequency SVM, trained four ways. This comparison was made after training; the
design itself was chosen earlier, by cross-validation. The next section explains the last
two columns.

| Features | Training images | Validation images | Same file history | AI images found, saved like a website |
| --- | --- | ---: | ---: | ---: |
| 68 recorded | originals | 80.67% | 80.93% | 82.4% |
| 68 recorded | originals, copies, patches | 82.13% | 81.20% | 77.9% |
| 586 new | originals | 98.67% | 92.13% | 52.8% |
| 586 new | originals, copies, patches | 97.47% | 96.00% | 88.8% |

- The new features bring the gain. The extra training images alone add 1.5 points.
- The third row scores highest, but partly because it tells PNG from JPEG: it misses
  47% of the AI images once they are saved like a website image. The last row is the
  model of this report.

## Does it find AI images, or only file types?

This matters more than the score itself. Without the copies, the same block spectra
reached 97.80% in cross-validation, but only 53.66% once every image was saved at
JPEG quality 75: the model then missed 90% of the AI images. It had partly learned
to tell PNG from JPEG. With the copies it keeps working:

| Validation images | Accuracy | AI images found | Real photos kept |
| --- | ---: | ---: | ---: |
| As they are | 97.47% | 98.9% | 96.0% |
| Saved once more like a real training photo | 96.00% | 96.0% | 96.0% |
| Same file history | 96.00% | 96.0% | 96.0% |
| Saved like a website | 91.73% | 88.8% | 94.7% |
| JPEG quality 85 | 94.00% | 93.3% | 94.7% |
| JPEG quality 75 | 91.20% | 88.8% | 93.6% |
| Saved twice: JPEG quality 90, then 80 | 72.40% | 47.5% | 97.3% |
| WebP quality 80 | 91.60% | 92.3% | 90.9% |
| Made 25% smaller | 53.67% | 8.5% | 98.8% |
| Made 25% larger | 63.87% | 29.3% | 98.4% |
| Cropped to 60-90% of each side, at a random place | 97.60% | 99.2% | 96.0% |
| Cropped the same way, then JPEG quality 85 | 92.67% | 89.6% | 95.7% |

Saving twice does harm for some pairs of qualities, above all 90 and then 80. JPEG 80 rounds
in steps twice as large as JPEG 90, so the second save adds fine noise and hides the traces.
In cross-validation on the training images, 52% of the AI images were found after this pair,
but 89% after random pairs of qualities from 70 to 95. Six ways of training on copies saved
twice were tried. They added at most 9 points for the bad pair, and those checked on random
pairs added 1 point there, so they were left out.

"Same file history" compares AI images saved once like a photo with photos as they
are, so the file type cannot help. The first four rows are in
`reports/r2_blocks/phase_6_results.json`; the others were measured with the app's code
after training. None of them chose a model or a setting. Made 25% smaller, 123 real
photos have a side below 256 pixels and cannot be scored; that row's accuracy is the mean
of the two rates.

The project rules treat scores near 98% as an alarm for shortcuts and leaks. The four
things they ask to recheck:

- Metadata: on the treated images, file details alone reach 58.1% in the recorded audit
  (limit 60%).
- Duplicates: no group of near-identical images crosses the split.
- Scaling: every scaler is fitted inside its own training fold.
- JPEG grid: AI images saved as JPEG are still found. Cropping, which shifts the 8x8 grid,
  changes almost nothing, as the table shows.

## How far can you trust a score?

The page shows a score from 0% (real) to 100% (AI-generated). This is how often the
answer was right, on the validation images and on the images from other places described
in the next section:

| Score | Validation images | Right | Other images | Right |
| --- | ---: | ---: | ---: | ---: |
| Below 5% or above 95% | 579 | 99.8% | 572 | 97.0% |
| 5% to 20%, or 80% to 95% | 112 | 96.4% | 198 | 87.9% |
| 20% to 80% | 59 | 76.3% | 160 | 65.0% |

Treat scores between 20% and 80% as unsure. The page says so when it shows one.

## Images from other places

An extra check, not part of the research plan: up to 150 images from each of seven other
public datasets, scored like an upload. Six samples were set aside before the design was
finished; the phone photos were added at the end. All were first scored after training, so
they chose nothing. None of them is a near-copy of a training or validation image: the
project's duplicate rule allows 4 bits, and the closest pair is 10 bits apart. The
ranges are 95% intervals.

| Source | Images | Usual longer side | Recorded model right | New model right | New model after JPEG quality 85 |
| --- | ---: | ---: | ---: | ---: | ---: |
| COCO photos | 149 | 640 px | 85.9% | 99.3% (96-100) | 100.0% |
| Food-101 photos | 150 | 512 px | 57.3% | 97.3% (93-99) | 97.3% |
| Oxford-IIIT Pet photos | 141 | 500 px | 92.9% | 97.9% (94-99) | 95.7% |
| Flickr2K photos | 40 | 2040 px | 62.5% | 97.5% (87-100) | 95.0% |
| DOCCI camera photos | 150 | 2048 px | 22.0% | 76.7% (69-83) | 79.3% |
| HDR+ phone photos (Nexus, Pixel) | 150 | 4048 px | 14.0% | 71.3% (64-78) | 78.7% |
| DiffusionDB, Stable Diffusion images | 150 | 640 px | 56.0% | 93.3% (88-96) | 74.7% |

- The Flickr2K photos are PNG files, like the AI images the model learned from, and
  97.5% of them are still kept as real. So the model does not simply read the file
  type.
- AI images in the size the model learned from are easier: of the 64 DiffusionDB
  images of 512x512 pixels it finds 96.9%, and 84.4% after JPEG quality 85.
- Most mistakes on large camera photos come with an unsure score: of the 35 DOCCI
  photos called AI-generated, 24 score 80% or less and 5 score more than 95%.

An earlier sample from the same datasets showed the problem with large photos and helped
to choose the fix. Its scores are therefore not listed as evidence.

## Limits

- One generator family, Stable Diffusion v1. Other generators were not tested.
- **Full-size phone and camera photos.** The new model calls 28.7% of the 150 phone photos
  (12 megapixels) and 23.3% of the 150 DOCCI photos (2,048 pixels) AI-generated. For the
  same photos shrunk to 1,600 pixels it is 2.7% and 3.3%. The photos in the
  training data had already been shrunk to about 500 pixels for the web. The app shows a
  caution for images above 1,024 pixels. For a demonstration with your own photos, shrink
  them to about 1,600 pixels first.
- **Resized images.** Made 25% smaller, only 8.5% of the validation AI images are found; made
  25% larger, 29.3%. Real photos are still kept (98.8% and 98.4%). Training on
  resized copies was tried. It helps, but costs 0.4 to 0.7 points on normal images and
  keeps fewer large photos, so it was left out.
- **Strong or repeated compression.** At JPEG quality 75 the model finds 88.8% of the
  validation AI images, and 47.5% when they were saved at quality 90 and then 80. On the
  DiffusionDB images it already drops at JPEG quality 85 (table above).
- About 200 design variants were compared by cross-validation on the 3,500 training
  images. An earlier version, without the extra patches, scored 96.67% on the
  validation images, and its mistakes there were looked at. The patches themselves
  were chosen with training images and the first outside sample. The validation score
  is therefore a little less independent than in the recorded run.

## Done

- `config_r2_blocks.yaml`: the new settings and separate output folders.
- `src/aidetect/block_spectrum.py`: averaged block spectra.
- `src/aidetect/resaved_copies.py`: plans and saves the copies and the extra patches; the
  test split gets none.
- `features.py`, `feature_extraction.py`, `train.py`, `training_runtime.py`, `freeze.py`
  in `src/aidetect/` and `scripts/extract_features.py`: use all three when a
  configuration asks for them. Older configurations give the same features and models
  as before.
- `app/`: a caution for images above 1,024 pixels, a line that says when the model is unsure
  and a note about resized images. Scores close to 0% or 100% are no longer rounded to exactly
  0.0% or 100.0%, and the probability bar no longer covers the model name.
- `scripts/run_demo.py`: shows the new model; `--profile r2_fast_rf_t4` shows the earlier one.
- `tests/test_block_spectrum.py`, `tests/test_resaved_copies.py`, `tests/test_blocks_profile.py`.

The run used commit `0a9f130` with Python 3.13.18 and the recorded library
versions, on 4 CPUs: 11 minutes for the features and 79 minutes for training. The
machine restarted once during training; the run continued from its own checkpoints, which
reuse only models whose settings, data and code match. It was also paused once for the
check of images saved twice.

## Tests

- Command: `python -m pytest -q`, run in four parts with Python 3.13 and with Python 3.11.
- Result with each version: 308 passed, 0 failed, 1 skipped. The skipped test checks the earlier
  model file, which is only on the team's Drive.
- `npx vitest run`: 21 passed. `npx playwright test`: 2 passed.
- Synthetic images cover a freeze, one evaluation and the app with this profile.
- After training, in the real page: a photo, an AI image and a large photo gave a class, a score
  and, for the large one, the caution. Fourteen unusual uploads (blank images, a screenshot, a
  cut-off file, a GIF and others) gave either a result or a clear message.
- The checks at the start of the Phase 7 freeze accept the training records and the six model
  files of this run. They then stop, as intended, because `practical_target.md` is not filled
  in. Nothing was frozen.
- Not run: anything that reads test images, and a physical phone.

## Outputs produced (paths)

- `artifacts/r2_blocks/`: selection records, library versions, results, split receipts.
- `reports/r2_blocks/`: results, figures, `practical_target.md` (pending),
  `model_hashes.json` and `extra_checks.json` (exact numbers of the checks made after
  training).
- The six model files are not in Git. Their SHA-256 values are in `model_hashes.json`.
- The comparisons behind the design are in `docs/checkpoint/` at commit `aff1a42`.
  That folder was removed afterwards.

## Checks for the team to run in Colab

Nothing here is needed to use the demo: copy `frequency_svm.joblib` into
`artifacts/r2_blocks/models/` and run `scripts/run_demo.py`.
The page shows a notice when scikit-learn, xgboost, numpy or joblib differs from the
training run. Another Python version alone gives no notice, because the model gave
identical scores with Python 3.11 and 3.13.

To repeat the run, mount Drive, set up a checkout that contains this report and the
pinned packages as usual, then run these cells in the project folder. They read
training and validation images only.

```python
# 1. Features. Finished batches are kept if Colab disconnects; run the cell again.
!python scripts/extract_features.py --config config_r2_blocks.yaml --split train --workers 2
!python scripts/extract_features.py --config config_r2_blocks.yaml --split val --workers 2
```

```python
# 2. Training refuses to replace saved results. Remove them from this Colab copy only.
!rm artifacts/r2_blocks/feature_choice.json artifacts/r2_blocks/primary_model.json
!rm artifacts/r2_blocks/training_results.json artifacts/r2_blocks/versions.json
!rm -r reports/r2_blocks/phase_6_results.json reports/r2_blocks/phase_6_results.md reports/r2_blocks/figures
```

```python
# 3. Training. Run this cell again after a disconnect: finished models are kept on Drive.
!python -u scripts/train_models.py --config config_r2_blocks.yaml --checkpoint-dir /content/drive/MyDrive/aidetect/r2_blocks/phase6_checkpoints
```

Expected: the validation table above, up to small rounding differences. Free Colab has
2 CPUs, so allow more time than the run described here.

Phase 7 with this profile would also need its sealed test features. Extract them only
after the team and the supervisor have chosen this profile:

```python
!python scripts/extract_features.py --config config_r2_blocks.yaml --split test --workers 2
```

## Assumptions I made

- The user's request allows new training on training and validation images. It does
  not allow test access. If training should have stayed in Colab, repeat the run above.
- `audit_result.json` is only on the team's Drive. This run used a small copy with the
  recorded status and manifest hash; the image checksums were all verified.
- The proposed practical target stays at 0.80 until the team decides.

## Open questions / anything I could not verify

- **Is the shortened spectrum allowed?** The averaged block spectrum is shortened with
  a cosine transform. The PRD excludes DCT features. This step works on the averaged
  FFT spectrum, not on the image, but the supervisor should confirm it. In an earlier
  comparison, before the extra patches, the best cross-validation score was 95.97%
  without this step and 96.51% with it.
- **Are the re-saved copies allowed?** The PRD excludes robustness to social-media
  compression. The copies are there to stop the model from learning the file type,
  not to claim robustness.
- **Are the extra patches allowed?** The frozen split is unchanged, but the 97 large
  training photos count about 18 more times each.
- **Should an image be judged by more than its centre patch?** Scoring five patches (the
  centre and four around it) and taking the mean was measured, but not built in. It would
  raise validation accuracy from 97.47% to 98.27%, keep 84.7% of the DOCCI photos and
  84.0% of the phone photos as real, and find 94.7% of the DiffusionDB images. The
  approved R2 treatment uses the centre patch only, so the team and the supervisor decide.
- **Should large photos be shrunk?** Shrinking photos above 1,600 pixels inside
  `preprocess_image` would avoid most false alarms (see Limits). The approved R2 treatment
  says "Do not resize". This would also need new features and new training.
- **Which profile goes to Phase 7?** The commands still default to
  `config_r2_fast_rf_t4.yaml`. Choose one before the freeze, never with test results.

## STOP

Waiting for team checks, the supervisor's answers and `PROCEED TO PHASE 7`.
