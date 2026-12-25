# Start here

@AGENTS.md

The line above loads the project's rules and full history. Keep it: without it, Claude Code
stops reading `AGENTS.md` as soon as this file exists. This file is only the short version:
where the work stands and how to continue. Update both when something changes.

## Where the work stands (25 December 2026)

The project tells AI-generated images from real photos with 2D-FFT features. The code is built and
the models are trained. The one-time final test (Phase 7) has not been run, so the report pack
(Phase 9) is still a template.

| Model | Learned from | Measured | Status |
| --- | --- | --- | --- |
| `config_r2_blocks.yaml` | Stable Diffusion v1.5 + ImageNet photos | 97.47% on validation | The demo's default. Needs team and supervisor acceptance. |
| `config_r2_fast_rf_t4.yaml` | the same images | 80.67% on validation | Recorded run of 31 October. Phase 7 commands use it by default. |
| Demo model for newer AI tools (two small neural networks on the same frequency features) | 24 families of AI tools (73 model names) and six photo sources | 69.7% of AI images and 94.5% of real photos right on 2,816 fresh images | Only a proposal, not applied. See below. |

**The last thing the user reported:** "i tested it with some ai images, it is not giving accurate
results". The first two models learned from Stable Diffusion v1.5 only. On the same fresh images
`r2_blocks` finds 23.3% of the AI images. A separate demo model that handles them much better is
ready in [`docs/newer_tools_study/`](docs/newer_tools_study/README.md), as a patch that has **not**
been applied. It is still weak on the newest tools of 2026 and on shrunk or strongly compressed
images. The project plan excludes tests across AI tools and deep-learning detectors, so the user has
to decide first.

## Decisions that are still open

1. **User:** should the demo offer the model for newer AI tools? If yes, follow "Put it into the
   demo" in the study's README and tell the user to inform the supervisor.
2. **User:** the same patch stops the demo's warning when only the Python version differs from
   training. This was offered on its own as well and not answered.
3. **Team and supervisor:** which profile goes to Phase 7; the practical target; the R2 scope; the
   changes in `reports/deviations.md`. All of these are `PENDING`.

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

## What is not in Git, and how to get it

| What | Where | Without access |
| --- | --- | --- |
| Models of `r2_blocks` | Team Drive, `aidetect/r2_blocks/`, three zip files. Unpack them in the project folder; hashes are in `reports/r2_blocks/model_hashes.json`. | Train again, see below. |
| Images, split, features | Team Drive, `aidetect/r2/data/` | `git show aff1a42:docs/checkpoint/scripts/rebuild.py` rebuilds the same images and split from the public dataset. |
| Model for newer AI tools | The user received `spectracheck_newer_tools_model.zip` on 25 December 2026. | `docs/newer_tools_study/README.md` has the steps to train it again. |

To train again, run `scripts/extract_features.py --split train` and `--split val`, then
`scripts/train_models.py`, each with `--config config_r2_blocks.yaml`. The
[report](reports/phase_6_blocks_report.md) has the exact steps.

## Working with the user

- Explain results in short, simple words and with numbers.
- Work on a branch and ask before anything goes to `main`. `AGENTS.md` still says to push to `main`
  only, but since 24 December the user has approved each merge separately. No pull request unless asked.
- GitHub runs the Python and browser tests on each push. Check that they passed before
  reporting something as done.
