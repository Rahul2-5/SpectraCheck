# SpectraCheck local prototype (Phase 8)

Run from the project root with Python 3.11+ and Node 22.12+.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
npm.cmd --prefix app/frontend ci
npm.cmd --prefix app/frontend run build
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. On macOS/Linux, replace the Windows Python path
with `.venv/bin/python` and `npm.cmd` with `npm`. The default service binds only
to the local computer; see [Testing on a phone](#testing-on-a-phone) to open it
from another device. It does not need a paid service, API key, or GPU.

For frontend development, keep the API running and use a second terminal:

```powershell
npm.cmd --prefix app/frontend run dev
```

Open http://127.0.0.1:5173. Vite proxies `/api` to the local Python service. To
use a non-default demo port, set `SPECTRACHECK_API_TARGET`, for example:

```powershell
$env:SPECTRACHECK_API_TARGET = "http://127.0.0.1:8001"
npm.cmd --prefix app/frontend run dev
```

## Supervisor development demonstration

The normal `app.backend.main:app` service requires a reviewed `FREEZE.lock` and
must remain unavailable until Phase 7 authorization. For a clearly separated
local demonstration, run the explicit demo entry point instead:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --host 127.0.0.1 --port 8000
```

Model files are not in Git, so copy the one you want to show into its folder
first. The demo checks the file against its recorded SHA-256 before loading it:

| Command option | Model file | Recorded hash |
| --- | --- | --- |
| none, or `--profile r2_blocks` | `artifacts/r2_blocks/models/frequency_svm.joblib` | `reports/r2_blocks/model_hashes.json` |
| `--profile r2_fast_rf_t4` (earlier, less accurate) | `artifacts/r2_fast_rf_t4/models/frequency_svm.joblib` | `reports/phase_6_fast_rf_t4_backup_hashes.json` |
| `--profile newer_tools` (not part of the study, see below) | `artifacts/newer_tools/models/frequency_model.joblib` | `artifacts/newer_tools/model_record.json` |

The user received the `r2_blocks` file on 25 December 2026 and the present `newer_tools` file on
27 December (`spectracheck_newer_tools_model_3.zip`; the two zips before do not fit any more). Keep them
on the team's Drive. The earlier file is in the Drive backup named in
`reports/phase_6_fast_rf_t4_report.md`. Without the file the page shows measurements
but no prediction, and the terminal names the missing path.

The demo does not read test data or create a freeze/evaluation artifact. The API and
UI label every response **DEVELOPMENT DEMO ONLY - NOT RESEARCH EVIDENCE**. Do not copy
demo predictions into Phase 7 or Phase 9 results.

### Demo-only profile for newer AI tools

The study's models learned from one AI tool, Stable Diffusion v1.5. `--profile newer_tools`
shows a separate model that learned from many tools. It is not a research run: it has no
frozen split, sealed test images or practical target, and `scripts/freeze.py` and
`scripts/evaluate_test.py` refuse its config. Its results and weak points are in
[the study](../docs/newer_tools_study/README.md).

- **Score.** It uses the patches listed under `demo` in `config_newer_tools.yaml`. Each
  patch goes through `preprocess_image`. The page shows the spectrum of the centre patch,
  as for the other models.
- **Model file.** A dictionary with three fitted scikit-learn models: `patch` judges each
  patch alone, `image` judges the mean and the spread of all patches, and `vote` turns
  the two scores into one probability. The first two are teams of four small neural networks
  on the frequency features, each team stored as one network. The file's hash is checked
  before it is loaded.
- **Speed.** An analysis takes about a fifth of the time that the version of 26 December needed on four
  processor cores, and a third on one core. This profile measures the patches side by side and with
  `app/backend/fast_features.py` (tests compare it with the research code), and for every profile the
  settings and the model are read again only after one of their files changed.
- **Notes in the file.** Metadata is one more factor of this profile only. A mark of an AI
  tool (the standard label for AI media, "Made with Google AI", settings of an AI program and
  a few others, see `app/backend/file_notes.py`) raises the score. Camera data lowers it, but
  less strongly: 50% becomes 5%. Missing notes count for neither side, because websites and
  chat apps remove them. File type and picture size are never used. The weights and the counts
  behind them are in `config_newer_tools.yaml`. The page shows what was found and the score of
  the picture alone.
- **Record.** `artifacts/newer_tools/model_record.json` is in Git, and the page takes
  everything it says about the model from it. The demo does not start with an incomplete
  record or one made for other settings.

| Record field | Content |
| --- | --- |
| `artifact_key` | model name shown on the page |
| `config_sha256` | `config_hash` of `config_newer_tools.yaml` |
| `model_sha256` | SHA-256 of `models/frequency_model.joblib` |
| `r0`, `k_mad` | feature settings used in training |
| `versions` | library versions used in training |
| `learned_from` | `ai_images` and `real_photos` (how many; the second also counts other pictures made by people), `ai_tools` and `photo_sources` (names as the page shows them, without duplicates) |
| `limits` | measured weak points in plain words, shown under **About the study** |
| `large_image` | `null`, or `side` in pixels and `caution`: images with a longer side carry this caution |

## Supplying the research model

The UI is available before model artifacts exist: it shows an image's frequency
measurements, and predictions remain disabled.
After the actual Phase 7 work is complete/reviewed, supply the trusted local
bundle from that run under the configured artifacts directory:

- `FREEZE.lock`, `feature_choice.json`, `primary_model.json`, `versions.json`.
- `models/frequency_<selected-model>.joblib` named by the primary-model record.
- The exact `config_r2_fast_rf_t4.yaml` and package source matching the lock.

Restore the ignored model binary from the verified Phase 6 Drive backup. The
adapter verifies config, primary/feature selection, model, version-record, and
package-source hashes before deserialization/inference. It confirms the
frequency model was selected on validation accuracy and warns when scikit-learn,
xgboost, numpy or joblib differs from the training run. Another Python version
alone gives no warning. Do not load unrelated downloaded pickle/joblib models.

This is serving-input verification, not another Phase 7 evaluation. The API
never opens sealed batches, split rows, test predictions, or results. App settings
live separately in `app/backend/settings.yaml`, leaving the research config hash
unchanged. Backend settings control upload bytes, maximum pixel count, supported
formats, and compiled frontend location.

## Upload and inference behavior

- One JPEG/PNG/WebP at a time, at most 10 MiB and 40 million pixels by default.
- The same `preprocess_image` and frequency extractor used by the research code.
- Binary label 1 is AI-generated; displayed probability is the model's AI column.
- With a verified model, the page shows the predicted class, probability, centered
  log spectrum, RAPSD, model-compatibility warnings, and the single-generator
  disclaimer. Without one, it shows the measurements and no class or probability.
- For a score from 20% to 80% the page answers "Not sure" instead of a class and says which
  way the score leans, because such answers are often wrong. The API still returns the class.
- Predictions for images with a longer side above `large_image_side` (1024 pixels, in
  `app/backend/settings.yaml`) carry a caution. The model learned from images about
  500 pixels wide and often mistakes full-size phone and camera photos for AI-generated images.
  A demo-only profile has its own limit and text in its record.
- Uploads use a bounded raw binary request stream and in-memory processing.
  There are no saved uploads or prediction histories; previews use revocable
  object URLs. No multipart spooling or external image service is involved.
- Corrupt, unsupported, undersized, and oversized images return clear errors.
  16-bit greyscale images are refused, because converting them would turn nearly
  every pixel white. Replacement/removal cancels pending browser requests and
  prevents stale results from appearing.

## API contract

| Route | Behavior |
| --- | --- |
| `GET /api/health` | Model readiness, supported target size/limit, warnings and disclaimer |
| `POST /api/analyze` | Raw encoded image bytes; spectrum PNG data URI and RAPSD coordinates, plus prediction, probability and any large-image `caution` when a verified model is connected |

Analysis statuses: 200 result; 413 upload too large; 422 invalid/unsupported or
undersized image; 503 the analysis itself failed, for example because a library
does not match. A missing or changed model is not an error: the result is 200
with `mode: feature_analysis` and no prediction. The API derives format from
encoded bytes, not a filename or MIME assertion.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_app_api.py
npm.cmd --prefix app/frontend test
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/frontend run test:browser
```

Browser tests use installed Chrome (`npx playwright install chrome` if needed),
mock only synthetic API responses, and include axe checks, desktop/mobile widths,
keyboard file selection, error handling, and result clearing. They do not supply
a research model. Touch/keyboard feel and safe areas on physical phones remain
a team check; desktop emulation is not evidence of real-device testing.

## Testing on a phone

The app refuses other devices unless you name this computer's network address.

1. Put the phone and the computer on the same trusted Wi-Fi.
2. Find the computer's IPv4 address with `ipconfig`, for example `192.168.1.20`.
3. Build the frontend as shown at the top, then start the app with that address.
   For the development demonstration:

   ```powershell
   .\.venv\Scripts\python.exe scripts/run_demo.py --host 192.168.1.20 --port 8000
   ```

   For the normal service:

   ```powershell
   $env:SPECTRACHECK_LAN_HOST = "192.168.1.20"
   .\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 192.168.1.20 --port 8000
   ```

4. If Windows asks about the firewall, allow private networks only. Then open
   `http://192.168.1.20:8000` on the phone.

While it runs, anyone on that network can open the app, and images travel to the
computer unencrypted. Do not use public Wi-Fi, and stop the app when you finish.

## Approved R2 experiment

The backend settings select `research_config: config_r2_fast_rf_t4.yaml`. All
referenced config/artifacts must be inside the serving project and match the
reviewed freeze.
R2 upload inference and extraction both consume original bytes through
`preprocess_image`, performing fixed-centre cropping and one JPEG generation.
Never supply the diagnostic's encoded patches as training or serving originals.
The UI scope note identifies fixed-centre-patch analysis. There is currently no
reviewed R2 research serving bundle because `FREEZE.lock` is not present;
analysis availability does not imply authorized research inference. Use the
explicit development-demo command above for supervisor software review only.
