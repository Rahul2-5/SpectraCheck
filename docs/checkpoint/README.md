# Checkpoint: more accurate model (24-25 December 2026)

Working notes for continuing this task in a new session. Delete this folder when the
task is finished. To continue, ask Claude to "continue from `docs/checkpoint/README.md`".

The user's request: "check for the accuracy scores , make the model more accurate and
make sure that it does what it is made for perfecctly".

## Where it stands

| Step | State |
| --- | --- |
| Check the recorded score | Done. The exact data, split and frequency SVM were rebuilt: 80.67% validation accuracy, ROC-AUC 0.8831, as recorded. |
| New profile `config_r2_blocks.yaml`, version 1 | In commit `31bf6ee`. Its frequency SVM scores **96.67% (725 of 750)** on validation. |
| Caution for large images in the app | Done, commit `d416f7e`; checked in a browser with version 1. |
| Version 2: also more reliable on large images | In the code. The three frequency models are trained; the frequency SVM scores **97.47% (731 of 750)** on validation. The pixel SVM is trained too (65.47%); the other two pixel models are still training. Cropped images keep the score (97.60%). Results: `results/v2_*.json`. |
| Images saved twice | Checked; no new design. Version 2 finds only 47% of the validation AI images saved at JPEG quality 90 and then 80. JPEG 80 rounds in steps twice as large as JPEG 90, which adds fine noise. Random pairs of qualities are fine (89% found in cross-validation). Six ways of training on copies saved twice were compared on training images; none met the rule set beforehand (10 points more at 90 then 80 and 3 points more at random pairs). See `results/saved_twice_*.txt`. |
| Demo with the new model, reports, model card | Prepared: `demo_profiles.patch` and `drafts/`. They need the final results. |

No test image, test feature, freeze or evaluation was used. Nothing is merged into `main`.

## Version 1 results (validation, 750 images)

| Model | Accuracy | ROC-AUC | Same file history |
| --- | ---: | ---: | ---: |
| Frequency SVM | 96.67% | 0.9958 | 95.47% |
| Frequency Random Forest | 89.60% | 0.9709 | 88.13% |
| Frequency XGBoost | 96.13% | 0.9935 | 94.53% |

"Same file history" gives AI images the same JPEG save that most real photos already have,
so the score cannot come from the file format. The frequency SVM fixes 127 of the recorded
model's 145 mistakes and makes 7 new ones. The run was stopped on purpose before the three
pixel models.

## Why there is a version 2

Images from other public datasets showed two weaknesses that validation hides, because
nearly all images in this dataset are about 500 pixels wide.

| Outside images (first sample) | Recorded model right | Version 1 right |
| --- | ---: | ---: |
| COCO photos, 148 | 89.2% | 98.6% |
| Food-101 photos, 150 | 52.7% | 94.0% |
| Oxford-IIIT Pet photos, 129 | 96.1% | 97.7% |
| Flickr2K photos (2K), 40 | 80.0% | 92.5% |
| **DOCCI camera photos (2048 px, JPEG 70-80), 150** | 22.7% | **60.7%** |
| DiffusionDB images (Stable Diffusion), 150 | 61.3% | 90.7% |

- **Large photos.** 39% of the DOCCI photos are called AI. Shrunk to at most 1024 pixels,
  only about 3% are. Only 90 of the 1,750 real training photos have a short side above 520.
- **Resized AI images.** In cross-validation, version 1 finds only 13% of AI images made
  25% smaller and 75% of those made 50% larger. It keeps 72% of real photos made 50% larger.

## Experiments for version 2 (training images only)

Three-fold cross-validation; each cell is balanced accuracy (AI found / real kept).
DOCCI is the first outside sample. SVM with C=145.28 and gamma=0.000707, not calibrated,
so the DOCCI numbers differ slightly from the table above. On 150 images, differences of a
few points are chance.

| Extra training rows | As they are | Saved for web | 25% smaller | 50% larger | DOCCI kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| none (version 1) | 96.3 (98/94) | 91.6 (92/92) | 55.4 (13/98) | 73.9 (75/72) | 58.7 |
| resized copies, both classes | 95.5 (98/93) | 91.0 (91/91) | 76.8 (57/97) | 84.3 (85/83) | 66.0 |
| resized copies + large patches, both classes | 96.0 (98/94) | 90.7 (89/92) | 75.5 (54/97) | 85.2 (81/89) | 72.7 |
| **large patches, both classes** (chosen) | 96.7 (98/95) | 91.7 (90/93) | 56.5 (15/98) | 74.6 (63/86) | 78.7 |
| large patches, real photos only | not run | not run | not run | not run | 94.0, but finds only 65% of compressed AI images (81% before) |

"Large patches" are random 256x256 patches from the 90 large training photos, matched by
as many patches from AI images; half as they are, half saved like a website image.
"Resized copies" are every training image scaled by a random factor from 0.6 to 2.

**Decision of 25 December: large patches for both classes, no resized copies.** Every way of
drawing the patches scored about the same (96.5 to 96.8 on images as they are), so the
simplest one is used: 1,750 per class, spread evenly over the training images that hold at
least four whole patches. Resized copies cost 0.4 to 0.7 points on normal images, also at half
the dose, and keep fewer large photos. The report must name resized images as a limit.
Leaving out the coarse block features (`blocks4`, `blocks6` in `subset.py`) makes every
result worse, so keep all 586 features.

## Next steps

1. Done: the version 2 design is chosen.
2. Done: it is in `src/aidetect/resaved_copies.py` (`plan_patches`), `train.py` and
   `config_r2_blocks.yaml`, with tests.
3. Extract features and train all six models from the clean clone with `official.sh`
   (estimated at about an hour). First move the version 1 features and checkpoints out of
   `drive/r2_blocks`: the settings changed, so they no longer match. Training and validation
   images only.
4. Check it: `check_patches.py`, `final_checks.py`, `paired.py`, and the **second** outside sample
   (`fresh_get.py`, then `fresh_check.py`), which nothing has used yet.
5. Apply `demo_profiles.patch`; publish records with `drafts/publish.py`; fill the report
   with `drafts/build_values.py` and `drafts/apply_docs.py`. The drafts describe version 2.
6. Run all tests on Python 3.11 and 3.13, push, and give the user the model file.
7. Ask the user before merging into `main`.

Still with the team: practical target, R2 scope and supervisor acceptance, acceptance of
the new profile, a check on a real phone. Phase 7 stays closed until then.

## Continue on a new machine

```bash
bash docs/checkpoint/resume.sh /path/to/new/scratch/folder
```

It rebuilds the Python environment, the exact manifest and split, and a clean clone of this
branch at `/content/ai-image-fft-detector`. It needs network access to `huggingface.co` and
its download hosts, which the user has already allowed for this environment.
`demo_profiles.patch` applies on this branch as it is. Tested on 24 December 2026: exact hashes,
4,250 images, under two minutes plus the download.

To repeat the version 2 comparisons, make their inputs in this order, from the scratch
folder with `PY=venv/bin/python`:

1. `bash official.sh`: features of the training and validation images, about 10 minutes.
   It then starts the training; stop it there if that is not wanted.
2. `$PY acc/outside_get.py <source> ds/outside` for `coco`, `food101`, `pets` and
   `diffusiondb`, and `$PY acc/big_get.py <source> ds/outside` for `docci` and `flickr2k`.
3. `$PY acc/outside_check.py` and `$PY acc/big_check.py`: features of those images.
   `big_check.py` ends by comparing the two models and needs both model files for that.
4. `$PY acc/patches.py`, `$PY acc/ai_patches.py` and `$PY acc/scaled.py <part>` for parts 0 to 3.
5. `$PY acc/subset.py <rows> <features>`: one comparison. The names are in the script.

## Model files

They are too large for Git. The user has them in `spectracheck_checkpoint_models.zip`.
Check the SHA-256 before opening one, because a `.joblib` file can run code. The scripts
expect the version 1 files in `drive/r2_blocks/phase6_checkpoints/` and the recorded model in
`oldrun/ck/`. Without the zip, `official.sh` and `acc/old_profile.sh` make them again.

| File in the zip | SHA-256 |
| --- | --- |
| `version_1/phase6_checkpoints/frequency_svm.joblib` | `5d68ebedefba2f8813555133d840468c244f01c17627c4ef203d12612251b744` |
| `version_1/phase6_checkpoints/frequency_rf.joblib` | `b6be2fbf9b1f8e7aa2d5d5373a90f69017e9331176bf1ad53922ba41ed6f2da9` |
| `version_1/phase6_checkpoints/frequency_xgb.joblib` | `7686bee6bdfb25f3c90a4031484b5accae6d83581d08bd4c6d809c3fa4c6738f` |
| `recorded_model_rebuilt/frequency_svm.joblib` | `93de4050f853ca8a8b688485757983389d3b37844f93f7732cb51e342ddfbcc6` |
