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
| Faster analysis | **Done and tested**, in this branch, now also for the default profile `r2_blocks`. |
| Better model | **A first trial is trained** on part of the new pictures, see "First trial". The demo still uses the model of 26 December. |
| New training pictures | Graphics, video stills and commercial AI tools are measured. The others are being measured, see "On the same machine". |
| New scripts for the study | Written, 22 tests pass. They are in `study_scripts.patch`, because the scripts in `docs/newer_tools_study` must stay those of the present model until it is replaced. |
| Final check | The 2,917 pictures are fixed: `lists/final_sample.csv.gz`; SHA-256 of the list on the machine `fc9e3eeb7272ed9d83ca7963cc37b95c046ea3d1db63766efd2e5def4bcbcb59`. **None of them has been scored.** |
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
where there is any. The default profile `r2_blocks` keeps its settings and model between pictures, too: 102 ms
of processor time instead of 299 ms for the PNG, with the same scores.

## Why the four weak points exist

- **Website copies:** the photos that go wrong are large ones that were shrunk a lot. Few such photos
  had website and chat copies in training. A second look at a smaller copy brought 0.5 points at most
  and was dropped.
- **Stills from AI videos:** there was almost no video in training.
- **Logos:** there was only one collection of logos in training.
- **Tools it has not learned:** only more and more varied tools help.

## First trial (27 December, 13:20 UTC)

Trained on 50,012 pictures, half of the new ones. Percent right on images for choosing (`scripts/weak.py`):

| | Present model | First trial |
| --- | ---: | ---: |
| Logos made by people kept | 59.6 | 83.5 |
| Covers kept | 71.0 | 79.5 |
| Other pictures made by people kept | 92.0 | 92.1 |
| AI pictures from Reddit found | 62.1 | 69.0 |
| Photos from Reddit kept | 80.2 | 76.9 |
| Stills from real videos kept | 42.3 | 56.4 |
| Website copies: photos kept | 83.9 | 80.7 |
| Website copies: AI found | 80.3 | 82.2 |
| AI tools that both have not learned: found | 83.4 | 87.1 |
| Photos kept, as they are | 94.5 | 92.8 |
| AI found, as it is | 85.9 | 86.9 |
| Photos kept, all copies | 89.6 | 87.3 |
| AI found, all copies | 79.7 | 81.4 |
| **Average of all lines** | **77.3** | **81.2** |

Rule for choosing, fixed before more results were known: the average of these lines, and ordinary photos
must not fall clearly below 94.5%. The trial misses the second part, because ordinary photos count for
58% of the real side in training instead of 75%. Being tried: fixed shares for photos, video stills and
drawn pictures, a wider network, several networks, blending pictures, hiding part of the measurements.

One thread trains ten times faster than four on a busy machine (8 minutes).

## New pictures

| Set | Pictures | What | List |
| --- | ---: | --- | --- |
| `graphics` | 4,103 | made by people: logos, book and album covers, posters, memes, cartoons, comics, games, vector drawings, old prints (3,180); AI logos, covers, cartoons (923) | `lists/graphics.csv.gz` |
| `video` | 5,427 | stills from 24 AI video tools (2,429) and from real videos (2,998); half of them saved again as a video first | `lists/video.csv.gz` |
| `reddit` | 6,157 | OpenFake's training pictures from Reddit: AI video stills, AI pictures, photos, real video stills | `lists/reddit.csv.gz` |
| `cfe` | about 2,300 | 19 commercial and other AI tools, LAION, camera originals without any compression | made by `stream.py cfe` |
| `cc` | about 1,100 | large Flickr photos | made by `stream.py cc` |
| `gs` | about 700 | AI pictures of 2,000 to 4,000 pixels, so that strong shrinking is no sign of a photo | made by `stream.py gs` |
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
   job again from `$S`; it skips what is done. After a restart of the machine first run
   `v6/lost.py forget JOB`, or up to 200 pictures per process stay missing. Jobs: `disk:reddit:train`,
   `disk:all5:posted`, `cc`, `gs`, `older`, and last `disk:final6:check`.

   ```bash
   cd $S && nice -n 5 venv/bin/python -W ignore v6/stream.py JOB 1 2
   ```

2. Join the measurements into training tables: `v6/merge.py all5 trial5 graphics video reddit cfe cc gs`.
3. Train with `v6/fit.py NAME [options] SET...`, compare with `v6/weak.py`, `v6/unseen.py` (tools left out
   of training) and `v6/more.py` (moved patches, small copies, charts). **Choose here only.**
4. Let somebody else try to break the chosen model before the final check, with own pictures.
5. Put the new scripts in place (`git apply docs/checkpoint/study_scripts.patch`), build the list with
   `v6/lists6.py`, install the model with `v6/install6.py`, then score the final sample **once** with
   `v6/final6_score.sh` and make the tables with `v6/table6.py` and `v6/checklist6.py`.
6. Update the results, study README (`v6/readme_static.md` holds the new sources), `AGENTS.md`, `CLAUDE.md`
   and `app/README.md`; run all tests; push; check GitHub; send the model as
   `spectracheck_newer_tools_model_3.zip`; ask before `main`.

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
| `merge.py`, `fit.py`, `trainq.sh`, `families.py` | training tables, training |
| `ev.py`, `weak.py`, `unseen.py`, `more.py`, `mean.py` | scores on the images for choosing |
| `final6_make.py`, `final_home.py`, `final6_score.sh`, `table6.py`, `checklist6.py` | the final check |
| `lists6.py`, `install6.py`, `readme_static.md` | list of training pictures, model record, sources |
| `speed.py`, `same_answers.py` | time per analysis, and whether the answers stayed the same |
| `earlier/` | scripts of 26 December for comparing, checking, lists, README and zip |
