# Project decisions

## 27 December 2026 - Demo model for newer AI tools: four weak points and speed, approved by user

The user quoted the weak points of the model of 26 December (logos made by people, stills from AI
videos, website copies of photos, AI tools it has not learned) and asked: "do somethin to improve
this and make it more efficient".

- **Faster.** An analysis with this model takes 66 to 120 ms instead of 315 to 560 ms on four processor
  cores, and 100 to 160 ms instead of 325 to 570 ms on one. With the default model it is 102 ms of processor time
  instead of 299 ms for a PNG of 1024 x 1024 pixels, with the same answers. The research code in `src/aidetect` is
  unchanged.
- **New model.** It learned from 30,319 AI images (66 families of tools) and 29,008 real pictures, in up
  to seven versions each. New are stills from AI and real videos, pictures from Reddit, many more logos
  and covers, and copies that were posted, enlarged, blurred or tilted. Two teams of four networks
  replace the two single networks; the demo runs them on one processor thread, because several made it slower.
- **Result.** On 2,888 new pictures, scored once at the end, it finds **86.7%** of the AI pictures and keeps
  **95.6%** of the photos and **89.1%** of other pictures made by people. The model of 26 December gets 83.7%,
  94.8% and 78.7% on the same pictures, the one of 25 December (then on `main`) 70.9%, 93.2% and 69.5%. The four weak
  points: logos 86% instead of 59%, stills from AI videos 75% instead of 68%, website copies of photos 78%
  instead of 75%, AI tools or versions without training pictures of that name 91% instead of 88%. Only the gain
  for logos is beyond doubt; the other three can still be chance (p = 0.12 each, corrected for four comparisons).
- **What the page shows.** It names a class only below 20% and above 80%. Clear wrong answers are halved: 4% of
  all pictures instead of 8% (25 December: 11%). Clear right ones are about as frequent as before: 67% and 66%
  (25 December: 52%). The scores of the model before were too extreme.
- **Weak points now.** 43% of the stills from real videos get an AI score above 50%; for 72% the page says "Not
  sure". The model of 25 December keeps more of them (61% against 57%) and more website copies of photos (82%
  against 78%). See [the study](newer_tools_study/README.md).
- **Review.** An independent review of a first candidate showed that it missed most AI pictures that are shown
  enlarged, as in a screenshot from a sharp screen. So enlarged and edited copies were added to the training, and
  the reviewer's tests were run again: 46 instead of 25 of 80 AI pictures enlarged by half are found. In exchange
  enlarged and blurred photos are called AI more often than before. A second independent agent recomputed all numbers
  of the final check; what it missed in the documents is now included.
- **Correction.** 8 of the 520 pictures made by people in the check of 26 December were also in that
  model's training, saved as another file type. Without them it keeps 82.8% of these pictures instead of
  83.1%. In the new check two such pictures do not count; this was decided before the run.
- **Scope.** As before: for the demo only, not for Phase 7 or the final report.

The user got these numbers, also where the model of 25 December is better, and the question whether to merge the
branch into `main`; it also holds the change of 26 December. The answer: "Merge into main".

Still pending: informing the supervisor about this model.

## 26 December 2026 - Demo model for newer AI tools: improvements requested by user

The user tried the model for newer AI tools with two AI images. Both were called "Real" with
an unsure score (35.3% and 41.8%).

- **Decision.** Asked whether to train an improved demo model and add a "Not sure" answer,
  the user answered "Improve demo model".
- **"Not sure".** For a score from 20% to 80% the page no longer names a class. It says which
  way the score leans.
- **Metadata.** The user then asked: "also let the model check the meta data as one of the
  factors to determine that its AI or real". The project plan uses metadata for the shortcut
  audit only. So this is a factor of the demo-only profile `newer_tools`; the research profiles
  do not use it. Of the training images and the images for choosing, 2,265 of 17,652 AI images
  have a mark of an AI tool and 1,266 of 10,895 photos have camera data; no image of the other
  class has it. Missing metadata, file type and picture size do not count.
- **A fault, found and fixed.** The first improved version found 86.1% of 1,543 AI images and kept
  95.4% of 1,080 photos. An independent review confirmed that, but showed that it called most
  charts, drawings and screenshots made by people AI (44 of 48 in its test). It was not released.
  1,520 such pictures were added to the training, and the new version was checked on new images.
- **New model.** It learned from 21,846 AI images (41 families of tools) and 16,694 real pictures,
  also from website and chat copies of both. On 2,001 new images, scored once at the end, it finds
  **85.8%** of the AI images and keeps **95.5%** of the photos and **83.1%** of other pictures made
  by people; the model before gets 71.8%, 92.9% and 77.7%. By the picture alone it is 84.5%, 94.9%
  and 83.1%. It keeps only 45% of the logos made by people (before 31%), is worse than before on
  website copies of photos (83% kept instead of 88%), and is no better on tools it has not learned.
  See [the study](newer_tools_study/README.md).
- **Scope.** As before: for the demo only, not for Phase 7 or the final report.

Still pending: informing the supervisor about this model.

## 25 December 2026 - Separate demo model for newer AI tools approved by user

The user tried the demo with recent AI images: "i tested it with some ai images, it is
not giving accurate results". The models on `main` learned from Stable Diffusion v1.5
only, so this is expected, but it makes the demo look broken.

- **Decision.** Asked whether to add a separate model to the demo as an extra option and
  merge it into `main`, the user answered "Merge new model".
- **Study.** The model learned from 13,969 images by 24 families of AI tools (73 model
  names) and 13,876 real photos. On 2,816 images that were kept back until the end it
  finds **69.7%** of the AI images and keeps **94.5%** of the real photos; the `r2_blocks`
  model gets 23.3% and 91.0%. It is weaker on the newest tools of 2026 and on shrunk or
  strongly compressed images. See [the study](newer_tools_study/README.md).
- **Demo.** `scripts/run_demo.py --profile newer_tools` shows it. Without this option the
  demo still shows the `r2_blocks` model. The research profiles and all recorded results
  are unchanged.
- **Scope.** The project plan excludes cross-generator evaluation and deep-learning
  detectors, and this model uses two small neural networks on the frequency features. It
  is for the demo only and must stay out of Phase 7 and the final report unless the
  supervisor agrees. The freeze and the test evaluation refuse its config.
- **Version notice.** The demo no longer warns when only the Python version differs from
  the training run, because the saved models give the same scores with 3.11 and 3.13.
- **CLAUDE.md.** Added at the user's request, so that other agents can resume the work.

Still pending: informing the supervisor about this model.

## 24-25 December 2026 - More accurate training profile requested by user

The user asked: "check for the accuracy scores , make the model more accurate and
make sure that it does what it is made for perfecctly". This allows new training on
training and validation images. It does not allow a freeze, an evaluation or any use
of test images.

- **New profile.** `config_r2_blocks.yaml` adds averaged block spectra, re-saved
  training copies and extra patches from large training images. Its frequency SVM
  reaches **97.47%** validation accuracy; the recorded run reaches 80.67% on the same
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

## 24 December 2026 - Fixes from the project check approved by user

The user asked for a check of the project and then chose "Make recommended
fixes". No trained model, config, frozen split, audit threshold or recorded
result changed, and nothing needs retraining.

- **Model check first.** The freeze and the evaluation load all six models,
  compare library versions with `versions.json` and score generated rows before
  they write the lock or the started marker. A missing library or an unreadable
  model can no longer use up the only evaluation.
- **Approval check.** Blank or placeholder names, numbers, reasons and dates are
  refused. R2 runs also need `R2 scope acceptance: Accepted`.
- **Brier score.** Added to the held-out results before any freeze or test
  access. It is descriptive and is not part of the H1, H1a or H1b decisions.
- **App.** Demo results show the development-demo label. Without a model the page
  offers measurements only. 16-bit greyscale images are refused. Other devices,
  such as a phone, can connect only through one named network address.
- **Tests.** App tests use a generated model, because the reviewed one is not in
  Git. A check of the reviewed model runs only where that file is present.
- **Left alone.** `src/aidetect/train.py` and `phase_6_results.md` keep a garbled
  `±`, because their hashes are part of the training evidence. (`train.py` was fixed
  later that day, when the new profile changed it anyway.)

The practical target, R2 scope acceptance and supervisor sign-off are still
pending. No freeze, evaluation, training or test access was run or authorized.

## 31 October 2026 - Narrower RF search explicitly approved

After observing the pixel RF's second candidate take about eight minutes, the
user selected **"Switch to faster RF search"**. `config_r2_fast_rf_t4.yaml`
uses **100–300 RF trees and max_features='sqrt'** for both feature sets, retaining
the remaining RF ranges, all SVM/XGBoost settings, six models, three shared folds,
ten candidates, seed 42 and unchanged R2 inputs. This supersedes the original
RF search ranges for the new profile only. Supervisor sign-off is unverified.

A guarded migration pins the original fast-run checkpoint contract, checks exact
code/environment/input/fold provenance, and reuses only completed identical SVM/
XGBoost pipelines plus the unaffected feature choice. Both RF searches restart
under the revised ranges; no RF model/candidate is reused. Old checkpoints and
records remain intact. New outputs/checkpoints have separate roots. Synthetic
migration/runtime checks: 18 passed in 12.69s. Real migration and all six models
subsequently completed and passed independent verification at 15:15:25 IST;
see `../reports/phase_6_fast_rf_t4_report.md`. Full local suite: 204 passed in
74.56s. Test values remain sealed; no Phase 7 authorization.

## 31 October 2026 - Faster CPU/T4 execution approved by user

The user approved the proposed performance changes after requesting a list first.
Opt-in `config_r2_fast.yaml` / `config_r2_fast_t4.yaml` reduce training to three
shared CV folds and ten candidates per model (180 fold fits); sigmoid SVM
calibration uses three folds. Six models, search ranges, feature-choice grid,
seed 42, frozen split, preprocessing and sealed-test rules remain unchanged.
This is an explicit amendment to the original five-fold/30-candidate protocol;
original configs/records stay unchanged and fast results use separate roots.
Supervisor sign-off is unverified. Optional T4 acceleration applies to XGBoost
only; CPU is the default. See `COLAB_PERFORMANCE.md` and the performance report.
Other phases receive CPU/resume guidance and optional bounded Phase 5 extraction
threads; no completed data phase or held-out evaluation is authorized to rerun.

## 30 October 2026 - R2 fixed-patch amendment approved by user

The user replied "aproved" after being directed to the R2 amendment and its
explicit fixed-patch treatment and narrower audit domain. R2 is implemented as
an opt-in experiment in `config_r2.yaml`, with independent roots and the same
0.60 probe limit. The raw failed audit remains preserved. User approval is
recorded; independent supervisor sign-off remains unverified. This task covers
the revised Phase 2 implementation/audit/split, not training or held-out evaluation.
Use `notebooks/colab_r2.ipynb` and explicit `--config config_r2.yaml` commands.

## 30 October 2026 - Full GenImage metadata feasibility result

The user downloaded and supplied `genimage_metadata.csv` for inspection. Two
independent counting passes agree: 2,681,150 total metadata rows; 174,000 SD1.5
rows, all 512x512; only 51 real 512x512 entries across all folders, including 7
in the SD1.5 folder. The investigated GenImage candidate cannot meet draft R1's
proposed minimum. See [the feasibility report](../reports/genimage_metadata_feasibility_2026-10-30.md).
No image acquisition or revised experimental treatment is approved by this finding.

## 30 October 2026 - Revised data protocol draft requested

Following the live failed Phase 2 audit and unsuccessful geometry-matching
diagnostics, the user selected **"Prepare a revised data protocol"**.
See [the R1 proposal](REVISED_DATA_PROTOCOL_PROPOSAL.md). This authorizes drafting
only. Native-source feasibility, matched acquisition, source/license/capacity
limits and team/supervisor review remain pending; no dataset change, download,
preprocessing change or downstream run is approved by this decision.

## 27 October 2026 - React prototype

The user requested React instead of Streamlit. This replaces the original PRD's
Phase 8/D3 framework choice; the source PRD files remain historical references.

- Interface: local React frontend, planned under `app/frontend/`.
- Inference: local Python HTTP API, planned under `app/backend/`, calling the
  shared `aidetect` preprocessing, feature extraction, and frozen primary model.
- Display: Real/AI-generated label, calibrated probability, log spectrum, RAPSD
  plot, and the same single-generator limitations note specified in the PRD.
- Upload handling: in memory; no saved uploads. Clear errors for invalid or
  undersized images. Check model/library versions and prediction parity.
- Cost/scope: free tools, local laptop demo, no paid inference API or hosting.
- Timing: implement in Phase 8 after the research pipeline is ready. Choose and
  pin the frontend build tooling and Python API library then, with appropriate
  upload/inference tests and local run instructions.

Streamlit was removed from current direct requirements. Earlier environment
reports intentionally retain their historical installed versions and check counts.
No React app or Python HTTP endpoint has been implemented by this planning change.

## 28 October 2026 - Phase 8 implementation authorized before real-data review

The user explicitly chose: "Build Phase 8 code now; keep real-data checks pending."
This overrides the timing gate in the Phase 7 report for software development
only. No actual Phase 7 freeze/evaluation/review or model accuracy is implied.

Phase 8 now uses React/Vite and a FastAPI service. Raw request streaming keeps
uploads in memory. The service reuses shared Python preprocessing, features, and
evaluation probability handling and checks the frozen serving bundle. With no
real model artifacts, the frontend displays an unavailable-model state.

UI work applies the `emil-design-eng` and `mobile-native` skills: restrained
motion, clear feedback, keyboard/focus support, readable contrast, responsive
layouts, safe-area padding, retained zoom, touch-aware hover, and reduced motion.
The full research config/source remains unchanged by app-specific settings.
