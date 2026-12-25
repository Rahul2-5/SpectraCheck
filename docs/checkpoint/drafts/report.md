# Phase 6 report: more accurate profile (`r2_blocks`)

25 December 2026. The user asked to check the accuracy scores, make the model more
accurate and make sure it does what it is made for.

**Result:** the new frequency SVM classifies **{acc}** of the validation images correctly
({n} of 750, 95% interval {ci}). The recorded model gets 80.67% (605 of 750) on the same
images. The new model fixes {fixed} of its 145 mistakes and makes {broken} new ones. On
images from other places it is good with ordinary photos, but it still calls many full-size
phone and camera photos AI-generated. It also misses most AI images that were made smaller.

These are validation scores. No test image, test feature, freeze or evaluation was used,
and team and supervisor approval are pending.

## Are the recorded scores right?

Yes. The dataset was downloaded again from its public source at the recorded
revision. The rebuilt manifest and split have the recorded hashes. Training the
recorded settings on these images, with the changed code, gives a frequency SVM with
the recorded scores: 80.67% validation accuracy, ROC-AUC {old_auc} and Brier score
{old_brier}.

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
(again {r0} and {k_mad}) and the primary model.

## Validation results

| Model | Cross-validation (mean ± SD) | Validation accuracy | ROC-AUC | Brier score | Recorded run |
| --- | ---: | ---: | ---: | ---: | ---: |
{model_rows}

Primary model: **{primary}**, chosen by validation accuracy as before.

## Does it find AI images, or only file types?

This matters more than the score itself. Without the copies, the same block spectra
reached 97.80% in cross-validation, but only 53.66% once every image was saved at
JPEG quality 75: the model then missed 90% of the AI images. It had partly learned
to tell PNG from JPEG. With the copies it keeps working:

| Validation images | Accuracy | AI images found | Real photos kept |
| --- | ---: | ---: | ---: |
{history_rows}

Saving twice does harm for some pairs of qualities, above all 90 and then 80. JPEG 80 rounds
in steps twice as large as JPEG 90, so the second save adds fine noise and hides the traces.
In cross-validation on the training images, 52% of the AI images were found after this pair,
but 89% after random pairs of qualities from 70 to 95. Six ways of training on copies saved
twice were tried. They added at most 9 points for the bad pair, and those checked on random
pairs added 1 point there, so they were left out.

"Same file history" compares AI images saved once like a photo with photos as they
are, so the file type cannot help. The first four rows are in
`reports/r2_blocks/phase_6_results.json`; the others were measured with the app's code
after training. None of them chose a model or a setting. Made 25% smaller, {too_small} real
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
{score_rows}

Treat scores between 20% and 80% as unsure. The page says so when it shows one.

## Images from other places

An extra check, not part of the research plan: up to 150 images from each of seven other
public datasets, scored like an upload. Six samples were set aside before the design was
finished; the phone photos were added at the end. All were first scored after training, so
they chose nothing. None of them is a near-copy of a training or validation image: the
project's duplicate rule allows 4 bits, and the closest pair is {closest} bits apart. The
ranges are 95% intervals.

| Source | Images | Usual longer side | Recorded model right | New model right | New model after JPEG quality 85 |
| --- | ---: | ---: | ---: | ---: | ---: |
{outside_rows}

- The Flickr2K photos are PNG files, like the AI images the model learned from, and
  {png_kept} of them are still kept as real. So the model does not simply read the file
  type.
- AI images in the size the model learned from are easier: of the {square_n} DiffusionDB
  images of 512x512 pixels it finds {square_found}, and {square_jpeg} after JPEG quality 85.
- Most mistakes on large camera photos come with an unsure score: of the {large_wrong} DOCCI
  photos called AI-generated, {large_unsure} score 80% or less and {large_sure} score more than 95%.

An earlier sample from the same datasets showed the problem with large photos and helped
to choose the fix. Its scores are therefore not listed as evidence.

## Limits

- One generator family, Stable Diffusion v1. Other generators were not tested.
{limits}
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

The run used commit `{commit}` with Python {python} and the recorded library
versions, on 4 CPUs: {extract_time} for the features and {train_time} for training. The
machine restarted once during training; the run continued from its own checkpoints, which
reuse only models whose settings, data and code match. It was also paused once for the
check of images saved twice.

## Tests

{tests}

## Outputs produced (paths)

- `artifacts/r2_blocks/`: selection records, library versions, results, split receipts.
- `reports/r2_blocks/`: results, figures, `practical_target.md` (pending),
  `model_hashes.json` and `extra_checks.json` (exact numbers of the checks made after
  training).
- The six model files are not in Git. Their SHA-256 values are in `model_hashes.json`.
- The comparisons behind the design are in `docs/checkpoint/` at commit `{checkpoint_commit}`.
  That folder was removed afterwards.

## Checks for the team to run in Colab

Nothing here is needed to use the demo: copy `frequency_svm.joblib` into
`artifacts/r2_blocks/models/` and run `scripts/run_demo.py`.
The page shows a notice when library versions differ. If only the Python version differs,
the notice is harmless: the model gave identical scores with Python 3.11 and 3.13.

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
  raise validation accuracy from {acc} to {five_val}, keep {five_large} of the DOCCI photos and
  {five_phone} of the phone photos as real, and find {five_sd} of the DiffusionDB images. The
  approved R2 treatment uses the centre patch only, so the team and the supervisor decide.
- **Should large photos be shrunk?** Shrinking photos above 1,600 pixels inside
  `preprocess_image` would avoid most false alarms (see Limits). The approved R2 treatment
  says "Do not resize". This would also need new features and new training.
- **Which profile goes to Phase 7?** The commands still default to
  `config_r2_fast_rf_t4.yaml`. Choose one before the freeze, never with test results.

## STOP

Waiting for team checks, the supervisor's answers and `PROCEED TO PHASE 7`.
