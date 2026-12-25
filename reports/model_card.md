# SpectraCheck model card

Status: **Template; held-out performance and approvals are pending.**

## Model identity

- Primary model: `frequency_svm` (calibrated RBF SVM).
- Experiment: `config_r2_fast_rf_t4.yaml`.
- Configuration SHA-256: `46dbd2c248195aae6eef02a2219a56747090b4bb5f88e3cfb372ced68515766f`.
- Feature selection: `r0=120`, `k_mad=5`.
- Model artifact: `artifacts/r2_fast_rf_t4/models/frequency_svm.joblib`.
- Artifact SHA-256: `f5eb064260349873ebeddb16dc090a0aa842ce7b844bfd0c0e203d97d578bbda`.

## Intended use

This is a local research prototype for comparing frequency-domain and pixel
baselines on the reviewed Stable Diffusion v1.5 R2 cohort. It is not an
authenticity service, production detector or cross-generator guarantee.

## Data and preprocessing

The R2 cohort contains real ImageNet photographs and Stable Diffusion v1.5
images. The shared version-2 preprocessing applies EXIF orientation, fixed
256x256 centre cropping with no upscaling, one JPEG quality-96 4:4:4 encoding,
grayscale conversion and float64 normalization to `[0, 1]`. Test data is sealed
until the authorized single evaluation.

## Features and training

The model consumes 68 ordered frequency features: energy ratio, spectral
entropy, 64 log-RAPSD ring values, peak count and peak strength. The centred FFT
uses the configured Hann window and epsilon. Training uses seed 42, fold-local
scaling, three shared CV/calibration folds and the recorded search contract.

## Validation evidence

The saved validation accuracy is 80.67% (605/750), ROC-AUC 0.883072 and Brier
score 0.135568. These values do not establish held-out performance.

## More accurate candidate

`config_r2_blocks.yaml` (25 December 2026) uses the same data, split and
preprocessing. The team and the supervisor have not accepted it yet.

- Primary model: `frequency_svm`; configuration SHA-256 `25dec2c1bb04bbeefbc1f758bd548de2385246386d61d5fa583f7116627d8e3f`.
- Model artifact: `artifacts/r2_blocks/models/frequency_svm.joblib`, SHA-256
  `3f831aaa7a4ab0d119b31200b197049429e39e4e888a911718657a500539385a`.
- Features: the same 68 values plus 518 averaged block-spectrum values.
- Training: also on two re-saved copies of every training image and on 1,750 extra
  patches per class from large training images.
- Validation accuracy: **97.47%** (731/750), ROC-AUC 0.9975, Brier score 0.0212.
- With the same file history for both classes: **96.00%** on validation images.
- On images from seven other public datasets it kept 97.3% to 99.3% of
  ordinary-size photos, 76.7% of large camera photos and 71.3% of full-size
  phone photos as real, and found 93.3% of the Stable Diffusion images. This extra
  check is not part of the research results.
- Weaker on heavily compressed files: 91.20% when every validation image is saved
  at JPEG quality 75. Do not use it on images that were made smaller or larger: see
  [the report](phase_6_blocks_report.md).

## Held-out performance

- Test accuracy: **TBD - populate only from committed Phase 7 results.**
- Confidence interval: **TBD**.
- ROC-AUC: **TBD**.
- Brier score: **TBD**.
- Statistical decisions: **TBD**.

## Limitations and risks

- One generator and one reviewed dataset scope.
- R2 is a treated-input amendment; the original raw shortcut audit remains a
  separate blocked finding.
- Performance may differ for other generators, cameras, screenshots and
  compression settings.
- Joblib/library compatibility is checked by the serving bundle; mismatches are
  warnings or fail-closed conditions, not silently ignored changes.

## Governance

- Practical target: proposed 0.80 validation accuracy; approval **PENDING**.
- R2 scope acceptance: **PENDING**.
- Supervisor approval: **PENDING**.
- Phase 7 freeze/evaluation authorization: **PENDING**.
