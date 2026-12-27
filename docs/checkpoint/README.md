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

| Step | State |
| --- | --- |
| Faster analysis | **Done and tested**, in this branch. |
| Better model | **Not trained yet.** The demo still uses the model of 26 December, so the four weak points are as they were. |
| New training pictures | About 15,700 are collected, more are read from their sources without being stored. Measuring them runs in the background, see "On the same machine". |
| New recipe and trainer | Written, 15 tests pass. They are in `study_scripts.patch`, because the scripts in `docs/newer_tools_study` must stay those of the present model until it is replaced. |
| Final check | 2,539 candidates (`lists/final_candidates.csv.gz`) and 178 videos (`lists/final_videos.csv.gz`) are listed. **None of them has been scored.** |
| Compare models, final check, documents, new zip | To do. |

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
where there is any. This is for the profile `newer_tools`; `r2_blocks` still reads its settings and
checks its model file twice for every picture, which could be improved the same way.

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
| `cfe` | about 2,300 | 19 commercial and other AI tools, LAION, camera originals without any compression | made by `stream.py cfe` |
| `cfs` | about 4,000 | hundreds of small AI models with one or two pictures each, and photos | made by `stream.py cfs` |
| `cc`, `spaq` | about 2,200 | large Flickr photos, phone photos | made by `stream.py cc`, `spaq` |
| `gs` | about 900 | AI pictures of 2,000 to 4,000 pixels, so that strong shrinking is no sign of a photo | made by `stream.py gs` |
| `older` | 10,534 | training pictures of 26 December that are no longer on disk: website, chat and posted copies | made by `stream.py older` |
| for choosing | 479 | logos, covers and real video stills; not for training | `lists/choose.csv.gz`, `lists/vchoose.csv.gz` |

A sixth training version is new: `posted`, a picture shrunk by a social network, often sharpened, and
saved as WebP or JPEG.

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
(below: `$S`), the parts of this round in `$S/v6`. The measuring started before the pause and runs on
as long as the machine does. It saves 200 pictures at a time.

1. See what is finished: `tail -n 1 $S/v6/*.log` (a finished job says "finished"). Start an unfinished
   job again from `$S`; it skips what is done. The order was `queue1.sh` to `queue4.sh`. A job that
   uses no processor time for minutes hangs: stop it and start it again.

   ```bash
   cd $S && nice -n 5 venv/bin/python -W ignore v6/stream.py JOB 2 3
   ```

2. Join the parts of each job (`cfe`, `older`, `cfs`, `cc`, `spaq`, `gs`, `graphics_train`, `video_train`,
   `reddit_train`, `all5_posted`, `trial5_posted`, `choose_check`, `vchoose_check`):

   ```bash
   cd $S && venv/bin/python v6/stream.py join JOB...
   ```

3. Get the new recipe and trainer, and let `patch_features.py` go: `git apply docs/checkpoint/study_scripts.patch`.
4. Build one training list. Leave out nearly black stills (`v6/idx/*/look.csv`, `std` below 8). The trainer
   weights every name in the column `model` by the root of its size. So the hundreds of small models in
   `cfs` need a few common names, or they would outweigh everything else.
5. Train one model at a time, with nothing else running (memory). Compare with `ev.py`, on tools left out
   of training, on moved patches (`earlier/shift.py`) and on equal file histories. Try larger or averaged
   networks. **Choose here only.**
6. Finish the final sample (`final6.py`, stills from the 178 videos and from the newest AI videos), leave
   out near copies of all pictures used before (`earlier/final5.py` shows how), write down the hash of the
   chosen model, then score it **once**, together with the present model and the one on `main`.
7. Update the record, lists, results, study README, `AGENTS.md`, `CLAUDE.md` and `app/README.md`; run all
   tests; push; check GitHub; send the model as `spectracheck_newer_tools_model_3.zip`; ask before `main`.

Limits met: Hugging Face allows about 500 requests to its lists and 3,000 to its files in five minutes;
the machine has 15 GB of memory for everything, so not more than about six processes at once.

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
| `stream.py`, `queue1.sh` to `queue4.sh` | measure the pictures |
| `ev.py` | scores on the images for choosing |
| `final6.py` | candidates for the final check |
| `speed.py`, `same_answers.py` | time per analysis, and whether the answers stayed the same |
| `earlier/` | scripts of 26 December for comparing, checking, lists, README and zip |
