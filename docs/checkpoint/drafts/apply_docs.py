"""Fill the report and the project docs from the result files. usage: apply_docs.py <values.json> [project folder]"""
import json, sys
from pathlib import Path
R = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/user/SpectraCheck"); D = Path(__file__).parent; v = json.load(open(sys.argv[1]))


def edit(path, pairs):
    p = R / path; s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        assert s.count(old) == 1, (path, s.count(old), old[:80]); s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")


def fill(text):
    for key, value in v.items(): text = text.replace("{" + key + "}", str(value))
    left = [w for w in __import__("re").findall(r"\{[a-z_]+\}", text)]
    assert not left, left
    return text


(R / "reports/phase_6_blocks_report.md").write_text(fill((D / "report.md").read_text()), encoding="utf-8")

edit("docs/DECISIONS.md", [("# Project decisions\n\n", fill('''# Project decisions

## 24-25 December 2026 - More accurate training profile requested by user

The user asked: "check for the accuracy scores , make the model more accurate and
make sure that it does what it is made for perfecctly". This allows new training on
training and validation images. It does not allow a freeze, an evaluation or any use
of test images.

- **New profile.** `config_r2_blocks.yaml` adds averaged block spectra, re-saved
  training copies and extra patches from large training images. Its frequency SVM
  reaches **{acc}** validation accuracy; the recorded run reaches 80.67% on the same
  images. See [the report](../reports/phase_6_blocks_report.md).
- **App.** The page shows a caution for images above 1,024 pixels, because both models
  more often mistake full-size camera photos for AI images. For scores from 20% to 80%
  it says that the model is unsure.
- **Measured, not built in.** Judging five patches of an image instead of the centre
  patch, or shrinking large photos first, would help further. Both change the approved R2
  treatment, so they are open questions in the report.
- **Recorded run unchanged.** Its config, models, results and hashes stay as they are.
  With the changed code and the same images, its frequency SVM gets the recorded scores.
- **Where it ran.** In a cloud session with the public dataset, not in Colab. The
  rebuilt manifest and split have the recorded hashes.
- **Demo.** `scripts/run_demo.py` shows the new model by default.
- **Phase 7.** The commands still default to `config_r2_fast_rf_t4.yaml`. The team and
  the supervisor choose one profile before the freeze.

Still pending: acceptance of the three changes (see `../reports/deviations.md`), the
practical target, R2 scope acceptance and supervisor sign-off.

''')), ('''- **Left alone.** `src/aidetect/train.py` and `phase_6_results.md` keep a garbled
  `±`, because their hashes are part of the training evidence.
''', '''- **Left alone.** `src/aidetect/train.py` and `phase_6_results.md` keep a garbled
  `±`, because their hashes are part of the training evidence. (`train.py` was fixed
  later that day, when the new profile changed it anyway.)
''')])

edit("reports/deviations.md", [("## Brier score in the held-out results\n", fill('''## More accurate profile: block spectra, re-saved copies and extra patches

`config_r2_blocks.yaml` (25 December 2026) differs from the recorded run in three ways.
The images, split, folds, seed, search ranges, number of candidates and the six models
are the same.

- **Averaged block spectra.** 518 values from the FFT of small overlapping blocks join
  the 68 frequency features. The averaged spectrum is shortened with a cosine
  transform. The PRD excludes DCT features; this step works on the averaged spectrum,
  not on the image, so the supervisor should confirm that it is acceptable. In an
  earlier comparison, before the extra patches, the best cross-validation score was
  95.97% without this step and 96.51% with it.
- **Re-saved training copies.** Every real photo is a JPEG and every AI image is a PNG,
  so each training image of both classes gets two re-saved copies. The PRD excludes
  robustness to social-media compression. The copies keep the model from learning the
  file type; they are not a robustness claim.
- **Extra training patches.** Only 97 of the 1,750 real training photos hold four
  separate 256x256 patches. Training adds 1,750 random patches per class from images
  that do, so some training images count more than once. The frozen split is unchanged.
- **Place of the run.** The user asked for it in a cloud session. The plan was for the
  team to run training in Colab.

- User request: recorded in `docs/DECISIONS.md`.
- Team acceptance: **PENDING**.
- Supervisor acceptance: **PENDING**.
- Config SHA-256: `{config_hash}`.

## Brier score in the held-out results
'''))])

edit("reports/model_card.md", [("## Held-out performance\n", fill('''## More accurate candidate

`config_r2_blocks.yaml` (25 December 2026) uses the same data, split and
preprocessing. The team and the supervisor have not accepted it yet.

- Primary model: `{primary}`; configuration SHA-256 `{config_hash}`.
- Model artifact: `artifacts/r2_blocks/models/{primary}.joblib`, SHA-256
  `{model_hash}`.
- Features: the same 68 values plus 518 averaged block-spectrum values.
- Training: also on two re-saved copies of every training image and on 1,750 extra
  patches per class from large training images.
- Validation accuracy: **{acc}** ({n}/750), ROC-AUC {auc}, Brier score {brier}.
- With the same file history for both classes: **{same_history}** on validation images.
- On images from seven other public datasets it kept {normal_low} to {normal_high} of
  ordinary-size photos, {large_kept} of large camera photos and {phone_kept} of full-size
  phone photos as real, and found {sd_found} of the Stable Diffusion images. This extra
  check is not part of the research results.
- Weaker on heavily compressed files: {q75} when every validation image is saved
  at JPEG quality 75. Do not use it on images that were made smaller or larger: see
  [the report](phase_6_blocks_report.md).

## Held-out performance
'''))])

edit("reports/phase_6_fast_rf_t4_report.md", [('''The generated `r2_fast_rf_t4/phase_6_results.md` prints this `±` as `Â±`. That file
and `src/aidetect/train.py`, which wrote it, stay unchanged because their hashes
are part of this run's recorded evidence.
''', '''The generated `r2_fast_rf_t4/phase_6_results.md` prints this `±` as `Â±`. That file
stays unchanged because its hash is part of this run's recorded evidence. The training
code of this run is at commit `3e1149d`; `src/aidetect/train.py` has changed since.
''')])

edit("reports/phase_9_report.md", [('''metadata. These are validation results, not held-out results.
''', fill('''metadata. These are validation results, not held-out results.

A more accurate candidate, `config_r2_blocks.yaml` ({acc} validation accuracy), waits
for team and supervisor acceptance: see
[`phase_6_blocks_report.md`](phase_6_blocks_report.md). Fill in this report from the
one profile that goes to Phase 7.
'''))])

edit("docs/COLAB_PERFORMANCE.md", [("# Faster Colab execution\n\n", """# Faster Colab execution

More accurate CPU profile: **`config_r2_blocks.yaml`** (25 December 2026). Its Colab
cells are in [`reports/phase_6_blocks_report.md`](../reports/phase_6_blocks_report.md);
the fast-training scripts below do not support it.

""")])

edit("docs/REPRODUCIBILITY_GUIDE.md", [("""the recorded split, feature-contract, artifact and report-root hashes. Do not
recreate the split or alter frozen inputs.
""", fill("""the recorded split, feature-contract, artifact and report-root hashes. Do not
recreate the split or alter frozen inputs.

If the team and the supervisor choose the more accurate `config_r2_blocks.yaml` for
Phase 7, use that name, its SHA-256 `{config_hash}`
and the `r2_blocks` folders in place of the `r2_fast_rf_t4` ones below.
"""))])

edit("README.md", [('''Phase 6 training on the real R2 data is complete. The selected model is a
frequency SVM with **80.67% validation accuracy** (605 of 750 images); see the
[Phase 6 report](reports/phase_6_fast_rf_t4_report.md). That is a validation
score, not the final result.

The one-time test evaluation (Phase 7) has not been run. It waits for the
[practical target](reports/r2_fast_rf_t4/practical_target.md) and the
supervisor's approval, so no held-out result or team review is claimed. The local
''', fill('''Phase 6 training on the real R2 data is complete. There are two frequency SVMs, scored
on the same 750 validation images:

| Profile | Validation accuracy | Status |
| --- | ---: | --- |
| `config_r2_blocks.yaml` ([report](reports/phase_6_blocks_report.md)) | **{acc}** ({n}) | More accurate; needs team and supervisor acceptance. The demo uses it. |
| `config_r2_fast_rf_t4.yaml` ([report](reports/phase_6_fast_rf_t4_report.md)) | 80.67% (605) | Recorded run of 31 October. Phase 7 commands use it by default. |

These are validation scores, not the final result.

The one-time test evaluation (Phase 7) has not been run. It needs one chosen profile,
that profile's `practical_target.md` and the supervisor's approval, so no held-out
result or team review is claimed. The local
''')), ('''## Phase 7: freeze and one-time test evaluation
''', '''### More accurate profile

`config_r2_blocks.yaml` keeps the images, split, folds, seed and search of the recorded
run and adds three things:

- **Averaged block spectra.** The patch is cut into overlapping blocks of 8, 16 and 32
  pixels, and the mean and spread of their FFT log power join the 68 features (586 in
  total). Stable Diffusion v1.5 leaves weak traces that show up in these averages.
- **Re-saved training copies.** Every real photo in the dataset is a JPEG and every AI
  image is a PNG. Two re-saved copies of each training image, for both classes, keep
  the models from learning the file type. Validation copies are only scored, and the
  test split gets none.
- **Extra patches from large images.** Few training photos are large, and models then
  mistake large camera photos for AI images. Training adds 1,750 random patches per
  class from training images that hold at least four separate patches.

`scripts/extract_features.py` and `scripts/train_models.py` do all three when they get
`--config config_r2_blocks.yaml`. The Colab cells, results and limits are in the
[report](reports/phase_6_blocks_report.md).

## Phase 7: freeze and one-time test evaluation
'''), ('''silently fall back to `config.yaml`.
''', '''silently fall back to `config.yaml`. If the team and the supervisor choose
`config_r2_blocks.yaml` instead, use that name and the `r2_blocks` folders in every
Phase 7 step below.
''')])

agents = R / "AGENTS.md"; lines = agents.read_text(encoding="utf-8").split("\n"); at = [i for i, l in enumerate(lines) if l.startswith("- **Checkpoint (24 December 2026)")]
assert len(at) == 1 and lines[at[0] + 1] == ""; del lines[at[0]:at[0] + 2]; agents.write_text("\n".join(lines), encoding="utf-8")
edit("AGENTS.md", [('''## Source and current state

''', fill('''## Source and current state

- **Latest verified state (25 December 2026): more accurate profile `config_r2_blocks.yaml`, trained at the user's request** ("check for the accuracy scores , make the model more accurate and make sure that it does what it is made for perfecctly"). Primary model: **{primary}**, **{acc} validation accuracy ({n}/750)**, AUC **{auc}**, Brier **{brier}**; the recorded run has 80.67% on the same images. With the same file history for both classes it scores **{same_history}**. An extra check on seven other public datasets kept {normal_low} to {normal_high} of ordinary-size photos, {large_kept} of large camera photos and {phone_kept} of full-size phone photos (the recorded model: {phone_old}) as real and found {sd_found} of Stable Diffusion images (descriptive, not research evidence). Three additions: averaged block spectra (518 values, 586 frequency features; `src/aidetect/block_spectrum.py`); two re-saved training copies per image of both classes, because every real photo is a JPEG and every AI image is a PNG; and 1,750 extra patches per class from training images that hold at least four, because only 97 real training photos do (both in `src/aidetect/resaved_copies.py`). The app cautions users about images above 1,024 pixels and says when the model is unsure (scores from 20% to 80%). Two further gains were measured but not built in, because they change the approved R2 treatment: the mean score of five patches, and shrinking large photos (open questions in the report). The recorded config, models, results and hashes are unchanged, and with the changed code the recorded frequency SVM still gets its recorded scores. Run in a cloud session from commit `{commit}` with the public dataset (identical manifest and split hashes), **train and validation images only**. Config SHA-256 `{config_hash}`. Report: `reports/phase_6_blocks_report.md`; records: `artifacts/r2_blocks/`, `reports/r2_blocks/`. Model files are not in Git; their hashes are in `reports/r2_blocks/model_hashes.json`. The demo shows the new model by default (`--profile r2_fast_rf_t4` for the earlier one). Phase 7 commands still default to `config_r2_fast_rf_t4.yaml`: the team and supervisor must choose one profile, accept the changes in `reports/deviations.md` and complete that profile's `practical_target.md`. **STOP before Phase 7 still applies: no freeze, evaluation or test access was run or authorized.**

''')), ('''`train.py`, `preprocess.py` and `features.py` still match the hashes in the Phase 6 training record: do not edit them for cosmetic reasons. ''', '''`preprocess.py` still matches its hash in the Phase 6 training record; `train.py` and `features.py` have changed since for the new profile (the recorded versions are at commit `3e1149d`). ''')])
print("docs written")
