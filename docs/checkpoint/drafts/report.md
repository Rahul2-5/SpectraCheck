# Phase 6 report: more accurate profile (`r2_blocks`)

24 December 2026. The user asked to check the accuracy scores, make the model more
accurate and make sure it does what it is made for.

**Result:** the new frequency SVM classifies **{acc} of the validation images
correctly ({n} of 750**, 95% interval {ci}). The recorded model gets 80.67% (605 of
750) on the same images. The new model fixes {fixed} of its 145 mistakes and makes
{broken} new ones. These are validation scores. No test image, test feature, freeze or
evaluation was used, and team and supervisor approval are pending.

## Are the recorded scores right?

Yes. The dataset was downloaded again from its public source at the recorded
revision. The rebuilt manifest and split have the recorded hashes. Training the
recorded settings on these images, with the changed code, gives the same frequency
SVM: 80.67% validation accuracy, ROC-AUC {old_auc} and Brier score {old_brier}.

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
  that websites use. Copies stay in the same fold as their original. The pixel
  models get the same copies.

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

"Same file history" compares AI images saved once like a photo with photos as they
are, so the file type cannot help. The first four rows are in
`reports/r2_blocks/phase_6_results.json`; the others were measured with the app's code
after training. None of them chose a model or a setting.

## Images from other places

An extra check, not part of the research plan and not used to choose anything: up to
150 random images from each of four other public datasets, scored like an upload.

| Source | Images | Recorded model right | New model right | New model after JPEG quality 85 |
| --- | ---: | ---: | ---: | ---: |
{outside_rows}

{square_n} of the Food-101 photos are 512x512, like every AI image in the training data. The
new model keeps {square_right} of them as real, so it does not go by image size.

## Limits

- One generator family, Stable Diffusion v1. Other generators were not tested.
{limits}
- About 170 design variants were compared by five-fold cross-validation on the 3,500
  training images. The chosen design scored 96.51% there. Validation images were
  used after the design was fixed.

## Done

- `config_r2_blocks.yaml`: the new settings and separate output folders.
- `src/aidetect/block_spectrum.py`: averaged block spectra.
- `src/aidetect/resaved_copies.py`: plans and saves the copies; the test split gets none.
- `features.py`, `feature_extraction.py`, `train.py`, `training_runtime.py`, `freeze.py`
  in `src/aidetect/` and `scripts/extract_features.py`: use both when a configuration
  asks for them. Older configurations give the same features and models as before.
- `scripts/run_demo.py`: shows the new model; `--profile r2_fast_rf_t4` shows the earlier one.
- `tests/test_block_spectrum.py`, `tests/test_resaved_copies.py`, `tests/test_blocks_profile.py`.

The run used commit `{commit}` with Python {python} and the recorded library
versions, on 4 CPUs: {extract_time} for the features and {train_time} for training.

## Tests

{tests}

## Outputs produced (paths)

- `artifacts/r2_blocks/`: selection records, library versions, results, split receipts.
- `reports/r2_blocks/`: results, figures, `practical_target.md` (pending),
  `model_hashes.json` and `extra_checks.json` (exact numbers of the checks made after
  training).
- The six model files are not in Git. Their SHA-256 values are in `model_hashes.json`.

## Checks for the team to run in Colab

Nothing here is needed to use the demo: copy `frequency_svm.joblib` into
`artifacts/r2_blocks/models/` and run `scripts/run_demo.py`.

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
  FFT spectrum, not on the image, but the supervisor should confirm it. Without it the
  best cross-validation score was 95.97%.
- **Are the re-saved copies allowed?** The PRD excludes robustness to social-media
  compression. The copies are there to stop the model from learning the file type,
  not to claim robustness.
- **Which profile goes to Phase 7?** The commands still default to
  `config_r2_fast_rf_t4.yaml`. Choose one before the freeze, never with test results.

## STOP

Waiting for team checks, the supervisor's answers and `PROCEED TO PHASE 7`.
