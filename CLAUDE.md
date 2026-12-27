# Start here

@AGENTS.md

The line above loads the project's rules and full history. Keep it: without it, Claude Code
stops reading `AGENTS.md` as soon as this file exists. This file is only the short version:
where the work stands and how to continue. Update both when something changes.

## Where the work stands (27 December 2026)

The project tells AI-generated images from real photos with 2D-FFT features. The code is built and
the models are trained. The one-time final test (Phase 7) has not been run, so the report pack
(Phase 9) is still a template.

| Model | Learned from | Measured | Status |
| --- | --- | --- | --- |
| `config_r2_blocks.yaml` | Stable Diffusion v1.5 + ImageNet photos | 97.47% on validation | The demo's default. Needs team and supervisor acceptance. |
| `config_r2_fast_rf_t4.yaml` | the same images | 80.67% on validation | Recorded run of 31 October. Phase 7 commands use it by default. |
| `config_newer_tools.yaml` (small neural networks on the same frequency features, plus notes in the file) | 66 families of AI tools, photos and video stills from many sources, and logos, charts, covers and screenshots made by people | 86.7% of AI images, 95.6% of photos, 89.1% of other pictures made by people and 57.5% of stills from real videos right on 2,888 fresh images | An option in the demo only. Not part of the research. |

**The third model was improved on 26 and 27 December. Both changes are on the branch
`claude/keen-albattani-vb2pfr`; the user has not approved them for `main` yet.**

- *27 December:* the user asked to improve its four weak points and "make it more efficient". Right answers
  now, before in brackets: logos made by people 86% (59%), stills from AI videos 75% (68%), website copies of
  photos 78% (75%), AI tools without training pictures of that name 91% (88%). Only the gain for logos is beyond
  doubt. The page gives half as many clear wrong answers (4% instead of 8%). An analysis takes 66 to 120 ms
  instead of 315 to 560 ms on four processor cores. It learned from 59,327 pictures instead of 38,540.
- *26 December:* the user's own two AI images were called "Real", so they asked to improve it and to "let the
  model check the meta data as one of the factors". A mark of an AI tool raises its score, camera data lowers
  it, and for 20% to 80% the page says "Not sure".
- **Still weak:** stills from real videos (43% get an AI score above 50%), website copies of large photos,
  photos that were enlarged or blurred, graphics made from photos. The first model, still on `main`, keeps more
  website copies of photos (82%) and stills from real videos (61% instead of 57%).
  [`docs/newer_tools_study/`](docs/newer_tools_study/README.md) has the results, limits, scripts and image lists.

The project plan excludes tests across AI tools and deep-learning detectors, and it uses metadata
only for checking the dataset. So the third model stays out of Phase 7 and the report, and the
supervisor must be told about it.

## Decisions that are still open

- **Team and supervisor:** which profile goes to Phase 7; the practical target; the R2 scope; the
  changes in `reports/deviations.md`, including the demo model for newer AI tools. All of these are
  `PENDING`.
- **User:** whether the two changes above go to `main`.

Never fill in an approval, name or date for the team. Ask, or leave it `PENDING`.

## Rules that are easy to break

1. **The test images are sealed.** Don't open, score or plot `test` rows or features. Only
   `scripts/evaluate_test.py` may, once, after the freeze. No freeze or evaluation is approved.
2. **Don't change recorded files:** both `config_r2_*` profiles above, the split, and everything
   in `artifacts/r2*/` and `reports/r2*/`. A new idea gets its own config and folders.
3. **Images, features and models never go into Git.**
4. **Models find shortcuts.** Every real photo in the dataset is a JPEG and every AI image a PNG,
   so a model can score very well by recognising the file type. Check every new model on copies
   with the same file history for both classes, and with patches moved by 1 to 15 pixels
   (JPEG and WebP store pictures in blocks). The study's README has the details.
5. **Report only what was run.** Validation scores are not final results.

## Where things are

| Folder | Content |
| --- | --- |
| `src/aidetect/`, `scripts/` | the package, and one command per step |
| `app/` | the demo: Python service and React page, see [`app/README.md`](app/README.md) |
| `reports/`, `artifacts/` | recorded results and their hashes |
| `docs/` | project plan, [decisions](docs/DECISIONS.md), the study for newer AI tools |
| `notebooks/` | the same steps for Colab |

## Set up a new machine

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pytest -q
npm --prefix app/frontend ci
npm --prefix app/frontend test
npm --prefix app/frontend run build
```

On Windows use `.\.venv\Scripts\python.exe` and `npm.cmd`. Python 3.11 and 3.13 are tested.
The tests need no dataset, model or internet.

**Start the demo** at `http://127.0.0.1:8000`. Without a model file it shows measurements only:

```bash
.venv/bin/python scripts/run_demo.py
```

With the model for newer AI tools:

```bash
.venv/bin/python scripts/run_demo.py --profile newer_tools
```

## What is not in Git, and how to get it

| What | Where | Without access |
| --- | --- | --- |
| Models of `r2_blocks` | Team Drive, `aidetect/r2_blocks/`, three zip files. Unpack them in the project folder; hashes are in `reports/r2_blocks/model_hashes.json`. | Train again, see below. |
| Images, split, features | Team Drive, `aidetect/r2/data/` | `git show aff1a42:docs/checkpoint/scripts/rebuild.py` rebuilds the same images and split from the public dataset. |
| Model for newer AI tools | The user received `spectracheck_newer_tools_model_3.zip` on 27 December 2026; the two zips before do not fit any more. Unpack it in the project folder; its hash is in `artifacts/newer_tools/model_record.json`. | `docs/newer_tools_study/README.md` has the steps to train it again. |

To train again, run `scripts/extract_features.py --split train` and `--split val`, then
`scripts/train_models.py`, each with `--config config_r2_blocks.yaml`. The
[report](reports/phase_6_blocks_report.md) has the exact steps.

## Working with the user

- Explain results in short, simple words and with numbers.
- Work on a branch and ask before anything goes to `main`. `AGENTS.md` still says to push to `main`
  only, but since 24 December the user has approved each merge separately. No pull request unless asked.
- GitHub runs the Python and browser tests on each push. Check that they passed before
  reporting something as done.
