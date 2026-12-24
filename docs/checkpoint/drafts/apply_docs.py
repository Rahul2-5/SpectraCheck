"""Fill the report and the project docs from the result files. usage: apply_docs.py <values.json>"""
import json, sys
from pathlib import Path
R = Path("/home/user/SpectraCheck"); D = Path(__file__).parent; v = json.load(open(sys.argv[1]))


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

## 24 December 2026 - More accurate training profile requested by user

The user asked: "check for the accuracy scores , make the model more accurate and
make sure that it does what it is made for perfecctly". This allows new training on
training and validation images. It does not allow a freeze, an evaluation or any use
of test images.

- **New profile.** `config_r2_blocks.yaml` adds averaged block spectra and re-saved
  training copies. Its frequency SVM reaches **{acc}** validation accuracy; the
  recorded run reaches 80.67% on the same images. See
  [the report](../reports/phase_6_blocks_report.md).
- **Recorded run unchanged.** Its config, models, results and hashes stay as they are.
  The changed code gives the same recorded model from the same images.
- **Where it ran.** In a cloud session with the public dataset, not in Colab. The
  rebuilt manifest and split have the recorded hashes.
- **Demo.** `scripts/run_demo.py` shows the new model by default.
- **Phase 7.** The commands still default to `config_r2_fast_rf_t4.yaml`. The team and
  the supervisor choose one profile before the freeze.

Still pending: acceptance of the two changes (see `../reports/deviations.md`), the
practical target, R2 scope acceptance and supervisor sign-off.

''')), ('''- **Left alone.** `src/aidetect/train.py` and `phase_6_results.md` keep a garbled
  `±`, because their hashes are part of the training evidence.
''', '''- **Left alone.** `src/aidetect/train.py` and `phase_6_results.md` keep a garbled
  `±`, because their hashes are part of the training evidence. (`train.py` was fixed
  later that day, when the new profile changed it anyway.)
''')])

edit("reports/deviations.md", [("## Brier score in the held-out results\n", fill('''## More accurate profile: block spectra and re-saved copies

`config_r2_blocks.yaml` (24 December 2026) differs from the recorded run in two ways.
The images, split, folds, seed, search ranges, number of candidates and the six models
are the same.

- **Averaged block spectra.** 518 values from the FFT of small overlapping blocks join
  the 68 frequency features. The averaged spectrum is shortened with a cosine
  transform. The PRD excludes DCT features; this step works on the averaged spectrum,
  not on the image, so the supervisor should confirm that it is acceptable. Without it
  the best cross-validation score was 95.97% instead of 96.51%.
- **Re-saved training copies.** Every real photo is a JPEG and every AI image is a PNG,
  so each training image of both classes gets two re-saved copies. The PRD excludes
  robustness to social-media compression. The copies keep the model from learning the
  file type; they are not a robustness claim.
- **Place of the run.** The user asked for it in a cloud session. The plan was for the
  team to run training in Colab.

- User request: recorded in `docs/DECISIONS.md`.
- Team acceptance: **PENDING**.
- Supervisor acceptance: **PENDING**.
- Config SHA-256: `{config_hash}`.

## Brier score in the held-out results
'''))])

edit("reports/model_card.md", [("## Held-out performance\n", fill('''## More accurate candidate

`config_r2_blocks.yaml` (24 December 2026) uses the same data, split and
preprocessing. The team and the supervisor have not accepted it yet.

- Primary model: `{primary}`; configuration SHA-256 `{config_hash}`.
- Model artifact: `artifacts/r2_blocks/models/{primary}.joblib`, SHA-256
  `{model_hash}`.
- Features: the same 68 values plus 518 averaged block-spectrum values.
- Training: also on two re-saved copies of every training image, for both classes.
- Validation accuracy: **{acc}** ({n}/750), ROC-AUC {auc}, Brier score {brier}.
- With the same file history for both classes: **{same_history}** on validation images.
- On images from four other public datasets it kept {real_low} to {real_high} of the real
  photos and found {sd_found} of the Stable Diffusion images. This extra check is not
  part of the research results.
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

More accurate CPU profile: **`config_r2_blocks.yaml`** (24 December 2026). Its Colab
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
run and adds two things:

- **Averaged block spectra.** The patch is cut into overlapping blocks of 8, 16 and 32
  pixels, and the mean and spread of their FFT log power join the 68 features (586 in
  total). Stable Diffusion v1.5 leaves weak traces that show up in these averages.
- **Re-saved training copies.** Every real photo in the dataset is a JPEG and every AI
  image is a PNG. Two re-saved copies of each training image, for both classes, keep
  the models from learning the file type. Validation copies are only scored, and the
  test split gets none.

`scripts/extract_features.py` and `scripts/train_models.py` do both when they get
`--config config_r2_blocks.yaml`. The Colab cells, results and limits are in the
[report](reports/phase_6_blocks_report.md).

## Phase 7: freeze and one-time test evaluation
'''), ('''silently fall back to `config.yaml`.
''', '''silently fall back to `config.yaml`. If the team and the supervisor choose
`config_r2_blocks.yaml` instead, use that name and the `r2_blocks` folders in every
Phase 7 step below.
''')])

edit("AGENTS.md", [('''## Source and current state

''', fill('''## Source and current state

- **Latest verified state (24 December 2026): more accurate profile `config_r2_blocks.yaml`, trained at the user's request** ("check for the accuracy scores , make the model more accurate and make sure that it does what it is made for perfecctly"). Primary model: **{primary}**, **{acc} validation accuracy ({n}/750)**, AUC **{auc}**, Brier **{brier}**; the recorded run has 80.67% on the same images. With the same file history for both classes it scores **{same_history}**. An extra check on four other public datasets kept {real_low} to {real_high} of real photos and found {sd_found} of Stable Diffusion images (descriptive, not research evidence). Two additions: averaged block spectra (518 values, 586 frequency features; `src/aidetect/block_spectrum.py`) and two re-saved training copies per image of both classes (`src/aidetect/resaved_copies.py`), because every real photo is a JPEG and every AI image is a PNG. The recorded config, models, results and hashes are unchanged, and the changed code still gives the recorded 80.67% model. Run in a cloud session from commit `{commit}` with the public dataset (identical manifest and split hashes), **train and validation images only**. Config SHA-256 `{config_hash}`. Report: `reports/phase_6_blocks_report.md`; records: `artifacts/r2_blocks/`, `reports/r2_blocks/`. Model files are not in Git; their hashes are in `reports/r2_blocks/model_hashes.json`. The demo shows the new model by default (`--profile r2_fast_rf_t4` for the earlier one). Phase 7 commands still default to `config_r2_fast_rf_t4.yaml`: the team and supervisor must choose one profile, accept the changes in `reports/deviations.md` and complete that profile's `practical_target.md`. **STOP before Phase 7 still applies: no freeze, evaluation or test access was run or authorized.**

''')), ('''`train.py`, `preprocess.py` and `features.py` still match the hashes in the Phase 6 training record: do not edit them for cosmetic reasons. ''', '''`preprocess.py` still matches its hash in the Phase 6 training record; `train.py` and `features.py` changed later that day for the new profile (the recorded versions are at commit `3e1149d`). ''')])
print("docs written")
