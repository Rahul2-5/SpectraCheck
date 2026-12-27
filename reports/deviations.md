# SpectraCheck experimental deviations

Status: **Template; decision records require team/supervisor completion.**

## R2 treated-input scope

The original raw-input shortcut audit was blocked. The approved R2 experiment
uses a separately documented treated-input domain: fixed 256x256 centre patches,
one common JPEG quality-96 4:4:4 encoding and the shared version-2 preprocessing
contract. The original raw finding is retained and must not be described as a
passed original audit.

- User implementation approval: recorded in project history.
- Team acceptance of the R2 scope: **PENDING**.
- Supervisor acceptance: **PENDING**.
- Decision date and rationale: **TBD**.

## Faster RF/T4 search profile

The final Phase 6 run used three shared CV/calibration folds and ten randomized
candidates per model. Both RF searches used the approved 100-300 tree range and
`max_features=sqrt`; the retained SVM/XGBoost settings, seed, six-model design
and frozen inputs were preserved. This differs from the original broader
5-fold/30-candidate plan.

- User approval: recorded in the Phase 6 completion evidence.
- Team/supervisor acceptance: **PENDING**.
- Final config SHA-256: `46dbd2c248195aae6eef02a2219a56747090b4bb5f88e3cfb372ced68515766f`.

## More accurate profile: block spectra, re-saved copies and extra patches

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
- Config SHA-256: `25dec2c1bb04bbeefbc1f758bd548de2385246386d61d5fa583f7116627d8e3f`.

## Demo model for newer AI tools (not part of the research)

`config_newer_tools.yaml` (25 December 2026) is an option of the demo. The PRD excludes
cross-generator evaluation and deep-learning detectors. This model learned from many
families of AI tools (66 since 27 December 2026) and uses small neural networks on the frequency
features, so it is outside the research scope. It is not used in Phase 7 or in the report pack, and
`scripts/freeze.py` and `scripts/evaluate_test.py` refuse its config. The demo's default
is still the `r2_blocks` model. Since 26 December 2026 it also uses notes in the file (metadata) as one
factor, at the user's request. The PRD uses metadata for the shortcut audit only, so the
research models do not use it.

- User approval: recorded in `docs/DECISIONS.md`.
- Supervisor informed: **PENDING**.
- Results and limits: `docs/newer_tools_study/README.md`.

## Brier score in the held-out results

Each model's Brier score was added to the Phase 7 results before any freeze or
test access. It is descriptive and does not change the preregistered tests.

- User approval: recorded in `docs/DECISIONS.md`.
- Team/supervisor acceptance: **PENDING**.

## Application framework decision

The application uses React/Vite with a local FastAPI service rather than the
PRD's earlier Streamlit direction. The backend reuses the Python preprocessing
and frequency-feature code; inference remains local and in memory.

- User decision: recorded in `docs/DECISIONS.md`.
- Supervisor/team review: **TBD**.

## Entries to add after Phase 7

- [ ] Record any freeze/evaluation interruption without rerunning the evaluator.
- [ ] Record any approved deviation from the preregistered statistical tests.
- [ ] Record final result/report commits and SHA-256 values.
- [ ] Record rejected or superseded analyses without deleting their evidence.
