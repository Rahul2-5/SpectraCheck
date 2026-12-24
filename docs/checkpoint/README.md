# Checkpoint: more accurate model (24 December 2026)

Working notes for continuing this task in a new session. Delete this folder when the
task is finished. To continue, ask Claude to "continue from `docs/checkpoint/README.md`".

The user's request: "check for the accuracy scores , make the model more accurate and
make sure that it does what it is made for perfecctly".

## Where it stands

| Step | State |
| --- | --- |
| Check the recorded score | Done. The exact data, split and frequency SVM were rebuilt: 80.67% validation accuracy, ROC-AUC 0.8831, as recorded. |
| New profile `config_r2_blocks.yaml`, version 1 | In commit `31bf6ee`. Its frequency SVM scores **96.67% (725 of 750)** on validation. |
| Caution for large images in the app | Done, commit `d416f7e`. |
| Version 2: also reliable on large and resized images | **In progress.** Design below; then features, training and checks. |
| Demo with the new model, reports, model card | Prepared: `demo_profiles.patch` and `drafts/`. They need the final results. |

No test image, test feature, freeze or evaluation was used. Nothing is merged into `main`.

## Version 1 results (validation, 750 images)

| Model | Accuracy | ROC-AUC | Same file history |
| --- | ---: | ---: | ---: |
| Frequency SVM | 96.67% | 0.9958 | 95.47% |
| Frequency Random Forest | 89.60% | 0.9709 | 88.13% |
| Frequency XGBoost | 96.13% | 0.9935 | 94.53% |

It fixes 127 of the recorded model's 145 mistakes and makes 7 new ones. The run was
stopped on purpose before the three pixel models.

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
  25% smaller and 75% of those made 50% larger.

## Experiments for version 2 (training images only)

Three-fold cross-validation; each cell is balanced accuracy (AI found / real kept).
DOCCI is the first outside sample. SVM with C=145.28 and gamma=0.000707.

| Extra training rows | As they are | Saved for web | 25% smaller | 50% larger | DOCCI kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| none (version 1) | 96.3 (98/94) | 91.6 (92/92) | 55.4 (13/98) | 73.9 (75/72) | 58.7 |
| resized copies, both classes | 95.5 (98/93) | 91.0 (91/91) | 76.8 (57/97) | 84.3 (85/83) | 66.0 |
| resized copies + large patches, both classes | 96.0 (98/94) | 90.7 (89/92) | 75.5 (54/97) | 85.2 (81/89) | 72.7 |
| large patches, both classes | not run | not run | not run | not run | 78.7 |
| large patches, real photos only | not run | not run | not run | not run | 94.0, but finds only 65% of compressed AI images (81% before) |

"Large patches" are random 256x256 patches from the 90 large training photos, matched by
as many patches from AI images; half as they are, half saved like a website image.
"Resized copies" are every training image scaled by a random factor from 0.6 to 2.

## Next steps

1. Choose the version 2 design with training images and the first outside sample.
2. Implement it in `src/aidetect/resaved_copies.py`, `train.py` and `config_r2_blocks.yaml`,
   with tests. Append new copy sets at the end of `COPY_SETS`, so older draws stay the same.
3. Extract features and train all six models from a clean checkout (`scripts/official.sh`,
   `scripts/train.sh`). Training and validation images only.
4. Check it: `final_checks.py`, `paired.py`, and the **second** outside sample
   (`fresh_get.py`), which must stay unused until the design is fixed.
5. Apply `demo_profiles.patch`; publish records with `drafts/publish.py`; fill the report
   with `drafts/build_values.py` and `drafts/apply_docs.py`. The drafts describe version 1.
6. Run all tests on Python 3.11 and 3.13, push, and give the user the model file.
7. Ask the user before merging into `main`.

Still with the team: practical target, R2 scope and supervisor acceptance, acceptance of
the new profile, a check on a real phone. Phase 7 stays closed until then.

## Continue on a new machine

```bash
bash docs/checkpoint/resume.sh /path/to/new/scratch/folder
```

Tested: it rebuilds the exact manifest and split in under two minutes, plus the 8 GB
download. It needs network access to `huggingface.co` and its download hosts, which the
user has already allowed for this environment. `demo_profiles.patch` applies on top of `d416f7e`.
