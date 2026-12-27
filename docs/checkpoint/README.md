# Checkpoint: improve the four weak points of the demo model (27 December 2026)

Working notes for continuing this task. Delete this folder when the task is finished. To continue,
ask Claude to "continue from `docs/checkpoint/README.md`".

**The user's request:** "do somethin to improve this and make it more efficient", about this list:

- Logos made by people: more than half are called AI.
- Stills from AI videos: it finds about 7 in 10.
- Photos copied from websites: about 1 in 6 is called AI.
- AI tools it has not learned: no real improvement (87% instead of 86%, on only 62 images).

It is about the demo-only model `newer_tools`. The research profiles, the sealed test images and
Phase 7 are not touched. Nothing of this branch is approved for `main` yet; ask before merging.

## Where it stands

State of 27 December, 15:15 UTC:

| Step | State |
| --- | --- |
| Faster analysis | **Done and tested**, in this branch, also for the default profile `r2_blocks`. |
| New training pictures | **Complete:** 59,327 pictures (30,319 AI, 29,008 real) instead of 38,540. |
| Recipe | Found, see "What works". An independent review of a first candidate found a new fault: enlarged AI pictures are called real. A seventh kind of training copy, `edited`, is being measured for 29,600 of the pictures. |
| Final training | To do: `train.py` with the seven versions; then compare by the rule in `scripts/rule.txt`. The demo still uses the model of 26 December. |
| New scripts for the study | Written, 30 tests pass. They are in `study_scripts.patch`, because the scripts in `docs/newer_tools_study` must stay those of the present model until it is replaced. |
| Final check | The 2,917 pictures are fixed: `lists/final_sample.csv.gz`; SHA-256 of the list on the machine `fc9e3eeb7272ed9d83ca7963cc37b95c046ea3d1db63766efd2e5def4bcbcb59`. **None of them has been scored.** |
| Final check, documents, new zip | To do. |

## What works

All numbers are for the images for choosing.

- **The present model remembers its training pictures.** It is right on 98.9% of them and on 92.7% of those
  set aside; for shrunk copies 94.4% and 80.4%. More pictures and leaving out half of the units of the
  `image` network in every training step help: at the same share of photos kept (94.5%) this network
  finds 81% to 85% of the AI pictures instead of 72%.
- **Teams.** Four networks of each kind, their mean score, stored as one network. The `patch` networks
  leave out one fifth of their units. Average of the 13 lines of `weak.py`: 82.0 to 82.5 with all new
  recipes, 77.3 with the present model.
- **More pictures alone do not help with tools it has not learned:** trained without 14 tools, it finds
  79% to 81% of their pictures at 95% photos kept, old or new pictures. With the new networks it is 81%, and
  for changed copies 71% instead of 68%.
- **Stills from videos:** the present model finds 81% of the AI stills but keeps only 37% of the real ones,
  so it hardly tells them apart (59% right on average). The new ones reach 66% to 70%.
- **Website copies** go wrong when the original is a large photo (72% to 76% kept, small ones 86%). These
  photos already count for more than half of the photos in training, so more weight will not fix it.
- **No gain:** a richer last step (97.6 to 97.8), other shares of photos, stills and drawings (they only
  exchange one kind of error for another), twice the weight decay, wider networks alone.

## The review of a first candidate

An independent agent tested a candidate without edited copies (`scripts/review_prompt.md` is its task):

- **Enlarged AI pictures are called real.** Found: 74 of 80 as files, 25 enlarged by half, 12 at twice the
  size (present model: 64, 18, 10). The recipe never enlarged a picture. Screenshots of a browser window
  show the same: 23 of 60 found. On 2,400 images for choosing, enlarged by half: 21% found with the
  present model, 30% with the best candidate; slightly blurred: about 60% found, 73% of the photos kept.
- **Cut to the same size and saved alike, no gain is visible** over the present model (about 100 AI pictures and
  65 to 87 photos per version, so differences below 6 to 8 points would not show).
- **Pictures made by people are much better:** 27 of 369 own test pictures called AI instead of 99. Weak
  kinds that are left: graphics made from photos (9 of 25), radar charts, sketches, gradients, 3D renders.
- No training picture is among those for choosing or in the final sample.

## Faster analysis

Time per picture on the same machine, average of 12 analyses:

| Picture | Before | Now |
| --- | ---: | ---: |
| PNG 1024 x 1024 | 287 ms | 68 ms |
| WebP 1024 x 1024 | 238 ms | 54 ms |
| JPEG 1920 x 1080 | 270 ms | 57 ms |
| JPEG 4000 x 3000 | 469 ms | 108 ms |

On 150 real files the answers are the same: same class, notes and cautions, and the AI probability
differs by at most 0.00004. What changed: the picture is decoded once instead of once per patch, the
features use half of the symmetric spectrum (`app/backend/fast_features.py`), the settings and the
model are read again only after their files changed, and camera data in PNG files is looked for only
where there is any. The default profile `r2_blocks` keeps its settings and model between pictures, too: 102 ms
of processor time instead of 299 ms for the PNG, with the same scores.

## Why the four weak points exist

- **Website copies:** the photos that go wrong are large ones that were shrunk a lot. Few such photos
  had website and chat copies in training. A second look at a smaller copy brought 0.5 points at most
  and was dropped.
- **Stills from AI videos:** there was almost no video in training.
- **Logos:** there was only one collection of logos in training.
- **Tools it has not learned:** only more and more varied tools help.

## New pictures

| Set | Pictures | What | List |
| --- | ---: | --- | --- |
| `graphics` | 4,103 | made by people: logos, book and album covers, posters, memes, cartoons, comics, games, vector drawings, old prints (3,180); AI logos, covers, cartoons (923) | `lists/graphics.csv.gz` |
| `video` | 5,427 | stills from 24 AI video tools (2,429) and from real videos (2,998); half of them saved again as a video first | `lists/video.csv.gz` |
| `reddit` | 6,157 | OpenFake's training pictures from Reddit: AI video stills, AI pictures, photos, real video stills | `lists/reddit.csv.gz` |
| `cfe` | 2,328 | 19 commercial and other AI tools, LAION, camera originals without any compression | `lists/cfe.csv.gz` |
| `cc` | 1,010 | large Flickr photos | `lists/cc.csv.gz` |
| `gs` | 311 | AI pictures of 2,000 to 4,000 pixels, so that strong shrinking is no sign of a photo | `lists/gs.csv.gz` |
| `coco` | 1,527 | everyday photos | `lists/coco.csv.gz` |
| `older` | 10,534 | training pictures of 26 December that are no longer on disk: website, chat and posted copies | made by `stream.py older` |
| for choosing | 479 | logos, covers and real video stills; not for training | `lists/choose.csv.gz`, `lists/vchoose.csv.gz` |

Two training versions are new: `posted`, a picture shrunk by a social network, often sharpened, and saved
as WebP or JPEG; and `edited`, a picture enlarged by 1.05 to 2.5 times (60%), slightly blurred, noisy or
tilted. The check versions got `enlarged` and `blurred`.

## The present model on the images for choosing

AI found / real kept, in percent. A new model has to beat this. `dev` and `g_dev` are the validation
images of 26 December (`lists/choose_earlier.csv.gz`; 600 everyday photos in it have no address), `final`
and `final5` are the used-up check images in the study's lists.

| Copy | `dev` | `final` | `final5` | `g_dev` (real only) |
| --- | ---: | ---: | ---: | ---: |
| as it is | 86 / 94 | 87 / 95 | 85 / 89 | 93 |
| JPEG 90 | 82 / 92 | | | |
| JPEG 80 | 83 / 91 | | | |
| WebP 80 | 83 / 83 | 82 / 84 | | |
| chat | 84 / 90 | 74 / 91 | | |
| small | 85 / 88 | | | |
| cropped | 78 / 94 | | | |
| screenshot | 78 / 90 | 68 / 93 | | |
| website | 84 / 81 | 82 / 79 | 81 / 81 | 89 |
| phone | 79 / 84 | 72 / 81 | 78 / 87 | |
| posted | 82 / 86 | 76 / 86 | 78 / 89 | 91 |
| **mean of all copies** | **85.3** | **83.7** | **83.7** | **92.5** |

`scripts/ev.py MODEL` prints all of them.

## On the same machine

The pictures, the measurements and all scripts are in `/tmp/claude-0/s/794284144744/scratchpad`
(below: `$S`), the parts of this round in `$S/v6`; the next version of the project is in `$S/v6/now6`.

1. `tail $S/v6/q_edited.log` must say "all done"; if not, run `v6/edited_train.sh 4` again, it goes on where
   it stopped (after a restart of the machine first `v6/lost.py forget NAME_edited`). In the same way
   `stream.py disk:final6:check` and then `disk:final6:edited_check` measure the copies of the final sample.
2. `v6/merge7.py` adds the new version to the training sets and puts them into `v6/t7`.
3. Train with the study's own script: `train.py MODEL v6/t7/all5 v6/t7/trial5 ...` (all twelve sets), then
   `v6/weak.py`, `v6/equal.py`, `v6/more.py`, `v6/unsure.py`. **Choose here only, by `rule.txt`.**
4. Repeat the reviewer's tests with the new model.
5. Install the model with `v6/install6.py` in `now6`, then score the final sample **once** with
   `v6/final6_score.sh` (from `$S`) and make the tables with `v6/table6.py` and `v6/checklist6.py`.
6. Write the study README (`readme_body.md`, `readme_rest.md` and `readme_static.md` are drafts), update
   `AGENTS.md`, `CLAUDE.md`, `docs/DECISIONS.md`, `reports/deviations.md` and `app/README.md`; run all tests; push;
   check GitHub; send the model as `spectracheck_newer_tools_model_3.zip`; ask before `main`.

`v6/lab.py` trains and compares single networks from one prepared copy of all rows (needs 3 GB in `/dev/shm`).

Limits met: Hugging Face allows about 500 requests to its lists and 3,000 to its files in five minutes;
and has announced a lower limit after large downloads without an account, so keep new downloads small.
The machine has 15 GB of memory for everything, so not more than about six processes at once.

## On a new machine

Images and measurements are not in Git, so they have to be made again. The lists hold the address of
every picture, and `docs/newer_tools_study/README.md` ("Repeat it") downloads and measures the 38,540
pictures of the present model. Measuring takes about one second of processor time per picture. The
scripts here expect the folder above; replace it with another one:

```bash
grep -rl /tmp/claude-0/s/794284144744/scratchpad docs/checkpoint/scripts | xargs sed -i "s#/tmp/claude-0/s/794284144744/scratchpad#$PWD/data/work#g"
```

| Script | What it does |
| --- | --- |
| `py/` | reads parts of large public files over the internet |
| `of_models.py`, `cf_index.py`, `gs_meta.py`, `gsv_meta.py`, `rapid_sets.py` | tables of what the collections hold, without pictures |
| `pics.py`, `vlist.py`, `vjobs.py`, `stills.py`, `reddit.py` | collect the pictures and video stills |
| `disk_index.py`, `hash6.py`, `sheet.py` | addresses on disk, fingerprints and dark frames, contact sheets |
| `stream.py`, `qa.sh`, `lost.py` | measure the pictures |
| `merge.py`, `merge7.py`, `edited_train.sh`, `coco.py`, `near.py`, `nearf.py`, `near_all.sh` | training tables, the new copies, search for near copies |
| `lab.py`, `net.py`, `labq.sh`, `fit.py`, `families.py` | training of single networks and whole models |
| `ev.py`, `weak.py`, `equal.py`, `unseen.py`, `more.py`, `unsure.py`, `video_stills_score.py`, `votes.py`, `gap.py`, `mean.py`, `labold.py` | scores on the images for choosing |
| `rule.txt`, `review_prompt.md` | the rule for choosing, the reviewer's task |
| `final6_make.py`, `final_home.py`, `final6_score.sh`, `table6.py`, `checklist6.py` | the final check |
| `lists6.py`, `install6.py`, `readme6.py`, `readme_*.md` | list of training pictures, model record, drafts of the study README |
| `speed.py`, `same_answers.py` | time per analysis, and whether the answers stayed the same |
| `earlier/` | scripts of 26 December for comparing, checking, lists, README and zip |
