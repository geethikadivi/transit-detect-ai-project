# PROGRESS.md – Development Progress Tracker

## Current Status
- **Completed Phases:** Phases 0–9 (verified), Phase 10 – CI/CD, Documentation & Portfolio Readiness (implemented & verified locally; awaiting final user review before any GitHub push)
- **Current Development Phase:** Phase 10 Complete (Local Verification Finished – Awaiting User Review / Explicit Push Approval)
- **Next Development Action:** User reviews the final completion report, CI workflow, `README.md`, `.gitignore`, and test results, and decides when/whether to initialize/push to GitHub.

---

## Completed Tasks
- **Phase 0:** Verified Python `3.11.9`, hardware/OS, compatibility research, and created planning files (`PROJECT_SPEC.md`, `AGENTS.md`, `PROGRESS.md`).
- **Phase 1 (Completed):** `.venv` (`Python 3.11.9`), `opencv-python==4.11.0.86`, `numpy==2.2.6`, `pytest==9.2.0`, webcam test (`"Transit Detect AI - Camera Test"`), 7/7 tests passed, manually verified.
- **Phase 2 (Completed):**
  - Installed `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, and `ultralytics==8.4.238` exclusively inside `.venv` (`torch.cuda.is_available() == False`).
  - Downloaded & verified official `yolov8n.pt` (`6,549,796` bytes, SHA256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`, AGPL-3.0, 80 COCO classes with class `5` = `bus`).
  - Downloaded CC BY 3.0 test video `data/london_bus_sample.webm` (*London United LTZ1129*, author `"BestBottleEver"`, Wikimedia Commons, `3,954,992` bytes, `1280x720`, 170 frames).
  - Implemented `config.py`, `.env.example`, `models/README.md`, `src/detector.py`, `src/performance.py`, recorded video support in `src/camera.py`, CLI detection mode in `main.py`, and unit tests.
  - Executed real CPU YOLOv8n detection across all 170 frames of `data/london_bus_sample.webm` and GUI CLI verification (`--max-frames 30`).
  - User manually verified recorded London bus video detection (cyan bounding box around the bus).
- **Phase 3 (Implemented, Awaiting Indian Test Media Approval & Manual Verification):**
  - Verified `ankandrew/open-image-models` `yolo-v9-t-384-license-plate-end2end` source, MIT license, dataset licensing note (upstream does not redistribute raw training dataset), and ONNX I/O specs (`images: [1, 3, 384, 384] float32`, `output0: ['batch', 7] float32`).
  - Installed `onnxruntime==1.32.0` (with `flatbuffers==26.12.11`, `protobuf==7.37.0`, MIT License) directly in `.venv` instead of `open-image-models` PyPI package to avoid pulling `opencv-python-headless` alongside `opencv-python==4.11.0.86` (`pip check`: no broken requirements).
  - Downloaded & verified official `models/yolo-v9-t-384-license-plates-end2end.onnx` (`7,771,218` bytes, SHA256 `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8`).
  - Implemented `src/plate_detector.py` (`PlateDetector`, `PlateDetection`, `letterbox_image`, `preprocess_plate_roi`, `parse_plate_predictions`, `draw_plate_detections`), extended `config.py`, `.env.example`, `src/performance.py`, and `main.py` (`--detect-plates`, still image preview support, preserved `--detect` and camera-only modes).
  - Added unit tests in `tests/test_plate_detector.py` and updated `tests/test_performance.py`, `requirements.txt`, `models/README.md`, and `README.md`.
  - **Indian Bus Test Media & Functional Verification (Approved Download):**
    - Downloaded 5 CC-licensed Indian bus images from Wikimedia Commons into gitignored `data/`:
      1. `data/indian_bus_bmtc_2014.jpg` — `File:A BMTC bus Public Transport Bangalore Karnataka India 2014.jpg` (`https://commons.wikimedia.org/wiki/File:A_BMTC_bus_Public_Transport_Bangalore_Karnataka_India_2014.jpg`), author **Ramesh NG**, license **CC BY-SA 2.0** (`https://creativecommons.org/licenses/by-sa/2.0`), `2612x1662`, `2,195,884` bytes, SHA256 `2191ba9d2d6570a74f4a3cfd95aa44c8a883577dd6e4b92377bf1f6046fa25fe`.
      2. `data/indian_bus_bmtc_big10.jpg` — `File:Bangalore BMTC BIG 10 Bus.jpg` (`https://commons.wikimedia.org/wiki/File:Bangalore_BMTC_BIG_10_Bus.jpg`), author **Ramesh NG**, license **CC BY-SA 2.0** (`https://creativecommons.org/licenses/by-sa/2.0`), `3173x1833`, `2,371,418` bytes, SHA256 `66ff66e4a8f33e50d4c46b98520cbcd914c00343448ea679287fceea313b17f7`.
      3. `data/indian_bus_dtc_ac.jpg` — `File:DTC AC Bus.jpg` (`https://commons.wikimedia.org/wiki/File:DTC_AC_Bus.jpg`), author **Ramesh NG**, license **CC BY-SA 2.0** (`https://creativecommons.org/licenses/by-sa/2.0`), `4000x3000`, `1,298,519` bytes, SHA256 `83e5a40209a51018f4b878e5a6112ac1e63d76b9bee88148eb95ab99c16a2535`.
      4. `data/indian_bus_ksrtc.jpg` — `File:KSRTC Ordinary Service Bus.jpg` (`https://commons.wikimedia.org/wiki/File:KSRTC_Ordinary_Service_Bus.jpg`), author **Outlander07**, license **CC BY-SA 3.0** (`https://creativecommons.org/licenses/by-sa/3.0`), `1081x936`, `948,583` bytes, SHA256 `d75943543949d5ed1c3615decfb638e6e610acdd971c3ebf94022fb32d5117ce`.
      5. `data/indian_bus_mumbai.jpg` — `File:Bus, Mumbai - India, April 15 2014. (14149239851).jpg` (`https://commons.wikimedia.org/wiki/File:Bus,_Mumbai_-_India,_April_15_2014._(14149239851).jpg`), author **Andrew Thomas**, license **CC BY-SA 2.0** (`https://creativecommons.org/licenses/by-sa/2.0`), `3888x2592`, `4,311,929` bytes, SHA256 `30340571c34bc637a3c362da4273a0305c27debcab7a39aef3120562880e9ec1`.
    - Hardened Phase 3 graceful handling & preview clarity:
      - Added non-finite (`NaN`/`inf`) row filtering in `parse_plate_predictions` (`src/plate_detector.py`).
      - Added explicit `"0 (none/unclear)"` plate status on the overlay (`src/performance.py`) and clear logging in `main.py` when buses are detected without a readable/visible number plate.
      - Scaled bounding box/label/overlay typography proportionally on high-resolution images (`> 1280px` wide) while keeping `<= 1280px` frames identical, and fitted large still-image preview windows to laptop display dimensions (`main.py`).
      - Added unit tests in `tests/test_plate_detector.py` and `tests/test_performance.py`.
    - **Preview Display Fit Fix & Final Phase 3 Verification:**
      - User manually verified `data/indian_bus_bmtc_2014.jpg` (bus conf `0.95`, plate conf `0.79`, bus `621 ms`, plate `15.5 ms`) and `data/indian_bus_bmtc_big10.jpg` (bus conf `0.94`, plate conf `0.84`, bus `964.6 ms`, plate `49.7 ms`), noting bottom window clipping on the `1280x752` Windows desktop work area (`GetSystemMetrics: 1280x800`). *(Note: confidence scores are model scores, not ground-truth accuracy.)*
      - Implemented `get_max_preview_size()` (`SPI_GETWORKAREA` minus window chrome margin -> `1177x647` on this laptop) and `resize_frame_to_fit()` in `src/camera.py`, applied to `run_camera_preview()` and `_run_image_preview()` (`main.py`) so only the display copy is resized while inference runs at full original image resolution.
      - Added unit test `test_resize_frame_to_fit_preserves_aspect_ratio_and_small_frames` in `tests/test_camera.py`.
- **Phase 4 (Implemented – Awaiting User Manual Verification):**
  - **Dependency Compatibility & Approved Stack Decision:**
    - Verified via `pip install --dry-run` that `paddleocr==3.8.0` (`paddlex[ocr-core]`) hard-requires `opencv-contrib-python==4.10.0.84`, `paddleocr==2.8.1`/`2.10.0` pull `opencv-contrib-python` (plus `numpy<2.0` or `opencv-python-headless`), and `easyocr==1.7.2` hard-requires `opencv-python-headless==5.1.0.95` — all conflicting with `AGENTS.md`'s single-`opencv-python` rule.
    - With explicit user approval, installed `rapidocr-onnxruntime==1.4.4` (Apache-2.0, runs official PaddleOCR PP-OCRv4 models via `onnxruntime==1.32.0`) alongside `PyYAML==6.0.5`, `Shapely==2.2.0`, `pyclipper==1.4.0`, `six==1.17.0`, `tqdm==4.70.1` inside `.venv` (`pip check`: `No broken requirements found.`, `opencv-python==4.11.0.86` remains sole OpenCV package, `numpy==2.2.6` preserved).
  - **Implemented Modules:**
    - `src/validator.py`: `normalize_plate_text` (uppercase ASCII alphanumeric without silent character guessing), `validate_indian_plate` (official Indian state/UT RTO codes, standard 1-line/2-line plates including 0-series-letter transport buses like `KL154290`, and Bharat `BH` series), and `PlateConfirmationTracker` (sliding-window multi-frame consensus).
    - `src/ocr_engine.py`: `preprocess_plate_for_ocr` (proportional upscaling for small plates + LAB CLAHE contrast enhancement + replicate border padding), `parse_rapidocr_output` (top-to-bottom row ordering for 2-line Indian plates), `PlateOcrEngine` (per-line confidence floor `>= 0.70`, zero character fabrication), and `draw_ocr_results`.
    - Extended `config.py`, `.env.example`, `src/performance.py`, and `main.py` (`--detect-ocr`, `--ocr-conf`, `--confirm-frames`), plus added `tests/test_validator.py`, `tests/test_ocr_engine.py`, and updated `tests/test_performance.py` and `requirements.txt`.
    - **Phase 4 User Manual Verification (Completed):**
      - User verified `data/indian_bus_bmtc_2014.jpg` (`KA01FA1762`, bus conf `0.95`, plate conf `0.79`, OCR conf `0.96`, OCR `1232.6 ms`) and `data/indian_bus_bmtc_big10.jpg` (`KA01FA2281`, bus conf `0.94`, plate conf `0.84`, OCR conf `0.98`, OCR `1087.7 ms`), and confirmed the preview window fits the laptop screen.
- **Phase 5 (Implemented – Awaiting User Manual Audio Verification):**
  - Verified Windows 11 + Python 3.11.9 compatibility and installed `pyttsx3==2.99`, `comtypes==1.5.0`, `pywin32==312`, `pypiwin32==223` inside `.venv` (`pip check`: `No broken requirements found.`; SAPI5 voices detected: `Microsoft David Desktop` and `Microsoft Zira Desktop`).
  - Implemented `src/duplicate_filter.py` (`DuplicateDetectionFilter` with normalized plate keys, thread-safe monotonic cooldown tracking, independent multi-bus timers, `filter_new`, `prune_expired`, `reset`).
  - Implemented `src/audio.py` (`format_plate_for_speech` spelling registration letters and digits individually e.g. `"Bus K A 0 1 F A 1 7 6 2"`, `AudioAnnouncer` non-blocking queue, dedicated COM-initialized worker thread, runtime mute/rate/volume controls, graceful fallback on SAPI5/audio errors, and clean shutdown/`flush`).
  - Integrated Phase 5 into `config.py`, `.env.example`, `src/performance.py`, and `main.py` (`--announce`, `--mute`, `--voice-rate`, `--voice-volume`, `--cooldown`, multi-frame confirmation on video, single-frame immediate testing on still images), plus added `tests/test_audio.py`, `tests/test_duplicate_filter.py`, and pinned `requirements.txt`.
  - **Phase 5 Verification (Completed):**
    - User manually verified spoken announcements on `data/indian_bus_bmtc_2014.jpg` and `data/indian_bus_bmtc_big10.jpg`.
    - Verified multi-frame confirmation (`--confirm-frames 2`), duplicate announcement suppression (`--cooldown 30`), and `--mute` on a 6-frame `bmtc_clip.mp4` video clip (`frames=6`, `audio_announced=1` unmuted vs. `audio_announced=0` muted).
- **Phase 6 (Implemented – Awaiting User Manual Verification):**
  - Implemented `src/database.py` (`DetectionDatabase`, `DetectionRecord`, `DatabaseError`) using Python standard-library `sqlite3` with strict `?` parameterized queries, `LIKE` wildcard escaping, and context-managed connection opening/closing (`data/transit_detect.db` default).
  - Supported automatic storage of validated registration numbers (`registration_number`, `raw_text`, `detected_date`, `detected_time`, `detected_at`, `source`, `bus_confidence`, `plate_confidence`, `ocr_confidence`, `status`) without saving raw camera frames or plate crops.
  - Enforced duplicate DB suppression at both runtime (`DuplicateDetectionFilter`) and DB level (`cooldown_seconds`).
  - Added search/date/source filtering (`list_detections`, `count_detections`), record retrieval (`get_detection`), deletion (`delete_detection`, `clear_all`), retention pruning (`delete_older_than`), and CSV export (`export_csv`).
  - Integrated DB persistence and CLI history commands into `config.py`, `.env.example`, and `main.py` (`--db-path`, `--no-db`, `--history`, `--search`, `--date-from`, `--date-to`, `--limit`, `--delete-id`, `--prune-days`, `--export-csv`), plus added `tests/test_database.py`.
  - **Phase 6 User Verification & Isolated Remaining Checks (Completed):**
    - User verified 4 stored records representing 3 unique buses in `data/transit_detect.db`, rejection of invalid registration text, and mute display.
    - Completed remaining automated CLI checks on isolated `scratch/phase6_isolated_verify.db` (preserving user's `data/transit_detect.db`): 6-frame cooldown suppression (`db_saved=1`), date range filtering, `KA01` search, CSV export (`3` rows), `--delete-id 2`, and `--prune-days 30`.
- **Phase 7 (Implemented – Awaiting User Manual Verification):**
  - **Dependency Compatibility & Windows Application Control Finding:**
    - Verified `streamlit==1.68.0` compatibility inside `.venv`; initial `pandas==3.1.2` import raised `ImportError: DLL load failed while importing aggregations: An Application Control policy has blocked this file.`
    - Resolved cleanly without modifying system security by pinning `pandas==2.3.3` (satisfies `streamlit==1.68.0` `pandas<4,>=1.5.3`) alongside `pytz==2026.6`; verified `import pandas` (`2.3.3`), `import streamlit` (`1.68.0`), and `pip check` (`No broken requirements found.`).
  - **Implemented Dashboard & Helpers:**
    - Created `.streamlit/config.toml` (Navy Blue `#0A192F` / `#112240`, Cyan `#00D4FF`, White `#F8FAFC` theme) and `src/dashboard_utils.py` (`classify_source_origin`, `compute_overview_metrics`, `build_analytics_data`, `records_to_csv_bytes`, `analyze_frame_with_pipeline` reusing all Phase 2–6 backend modules).
    - Created `app.py` with 6-page sidebar navigation (`Overview`, `Live Detection`, `Upload Media`, `Detection History`, `Analytics & Performance`, `About & Workflow`), `@st.cache_resource` model & singleton `AudioAnnouncer` worker caching, safe `Start`/`Stop` webcam controls releasing `CameraCapture` on stop/navigation/error, clear `Live Camera` vs `Uploaded Media` distinction, CSV download, SQLite search/date-filter/delete/prune, real charts (`st.bar_chart`), real FPS/latency telemetry, and loading/error/empty states.
    - Added `tests/test_dashboard_utils.py` (unit tests + `Streamlit AppTest` rendering all 6 pages) and updated `requirements.txt`, `PROGRESS.md`, and `README.md`.
    - **Phase 7 User Manual Verification (Completed):**
      - User verified all six dashboard sections, image detection, webcam streaming, audio announcements, SQLite storage, registration search, date filtering, CSV export, and analytics.
- **Phase 8 (Implemented – Awaiting User Manual Verification):**
  - **Multi-Source Integration & Security Hardening (`src/camera.py`, `src/dashboard_utils.py`, `main.py`, `app.py`):**
    - Added `redact_source_credentials()`, `validate_camera_source()` (`rtsp`/`rtsps`/`http`/`https` scheme & hostname checks, non-negative camera indices, file existence), `probe_available_cameras(max_index=3)` (always releases probed handles), and `CameraCapture.is_stream_source` + `CAP_PROP_BUFFERSIZE=1` for live/network feeds.
    - Masked embedded URL credentials before logging, UI rendering, and SQLite insertion across both `main.py` and `src/dashboard_utils.py`.
    - Updated `app.py` **Live Detection** with explicit source-type selector (`Laptop Webcam (Index 0)`, `External USB Camera` with index picker & camera scanner, `Authorized IP Stream (RTSP / HTTP)` requiring explicit authorization checkbox, and `Local Video File`), plus graceful 0-frame/corrupted video and image decoding error handling.
    - Preserved `classify_source_origin()` (`Live Camera` for `live:`/`usb:`/`ip:`/indices/URLs, `Uploaded Media` for `upload:`, `CLI / Sample Media` for `file:`/local media) and all existing user records in `data/transit_detect.db`.
    - Added Phase 8 unit & integration tests in `tests/test_camera.py` and `tests/test_dashboard_utils.py`.
    - **Phase 8 User Verification (Completed for Available Hardware):**
      - User verified laptop webcam, camera index scanning, unavailable camera error handling, detection history, search, date filtering, CSV export, and record deletion. *(External USB and IP camera hardware remain unverified physically due to hardware unavailability.)*
- **Phase 9 (Implemented & Benchmarked – Awaiting User Manual Verification):**
  - **Bug Fixes & CPU Performance Optimizations:**
    - Fixed Streamlit `@st.cache_resource` cache-key bug on `get_shared_audio_announcer()` in `app.py` (removed `rate/volume/muted` parameters so UI slider/toggle changes reuse the single background audio worker instead of spawning duplicate threads).
    - Tuned PyTorch intra-op threads (`min(6, max(2, cpu_count // 2))`) and pre-downscaled oversized frames (`> 1280px` wide) solely for YOLOv8n bus inference (`src/detector.py`) while keeping full-resolution crops for plate & OCR stages.
    - Configured `onnxruntime.SessionOptions()` (`ORT_ENABLE_ALL`, `intra_op_num_threads=4`, `inter_op_num_threads=1`) and `cv2.dnn.blobFromImage` preprocessing in `src/plate_detector.py`.
    - Tuned `RapidOCR` CPU settings (`det_limit_side_len=320`, `det_limit_type="min"`, `intra_op_num_threads=4`, `inter_op_num_threads=1`) in `src/ocr_engine.py`, eliminating the default `736px` upscaling overhead and 22-thread core contention.
    - Added `PlateOcrCache` (spatial `bbox_iou >= 0.55` + short-term TTL / `max_skips` throttling for confirmed plates and repeated stationary non-plate ROIs) across `src/ocr_engine.py`, `src/dashboard_utils.py`, `main.py`, and `app.py` to skip redundant OCR on video streams.
    - Resized live/upload display frames (`960x540`) before `st.image()` and skipped redundant metric/table re-renders on skipped frames in `app.py` to prevent UI freezing.
  - **Phase 9 User Verification (Completed):**
    - User manually verified Phase 9 (`78 passed`), Indian bus detection, registration recognition, audio announcements, recorded video processing, SQLite history, CSV export, and dashboard functionality, plus confirmed London bus does not speak/store invalid UK plates. External USB & IP cameras remain physically untested due to hardware unavailability.
- **Phase 10.2 (Adaptive Multi-Pass OCR & Evidence-Gated Validation – `src/ocr_engine.py`, `src/validator.py`):**
  - Added `build_alternative_ocr_preprocesses()` (`aspect_deskew`, `sharpened_up`, `gray_contrast`) to compensate for horizontally compressed two-line commercial plates, mild skew, blur, and glare; triggered only when primary OCR fails validation (and skipped on high-confidence clear ads or unambiguous non-Indian strings).
  - Added `resolve_indian_plate_with_evidence()` in `src/validator.py` requiring independent multi-pass OCR corroboration for visually confusable characters (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`), added non-zero RTO district code check (`int(district_code) == 0` rejected so `"KA0IFA..."` cannot pass falsely), and preserved both initial `raw_text` (`'MH-OI LA6269'`) and validated `normalized_text` (`'MH01LA6269'`) cleanly for SQLite & UI transparency.
  - Verified on `indian_bus_mumbai.jpg`: recognized `MH01LA6269` (`raw='MH-OI LA6269'`, `pass_ocr='MH-01 LA6269'`, `ocr_conf=0.861`, `audio_announced=1` under live SAPI5 `--voice-volume 0.0`, `db_id=1`, cooldown duplicate `db_saved=0`), while cleanly rejecting Devanagari text and ad `"IYER"`.
  - Preserved `KA01FA1762` (`0.937`), `KA01FA2281` (`0.978`), `KL154290` (`0.997`), `indian_bus_dtc_ac.jpg` rejection (`OL1P C9036`), and `london_bus_sample.webm` (`30` frames, `display_fps=3.19`, `avg_ocr_ms=176.72`, `db_saved=0`).
  - Added 4 regression tests (`tests/test_validator.py` + `tests/test_ocr_engine.py`); full suite **`85 passed`**.
- **Phase 10.1 (Number Plate Detection Improvement – `src/plate_detector.py`, `src/ocr_engine.py`, `tests/test_plate_detector.py`):**
  - Diagnosed `data/indian_bus_mumbai.jpg` (`3888x2592`, Bus 0 ROI `3335x1880`): direct `384x384` letterboxing shrunk the front-right painted yellow plate (`123x122 px`) by `0.115x` (~`14x14 px`), causing zero ONNX plate detections on Bus 0.
  - Added multi-scale overlapping lower-band tiling (`_generate_multiscale_tiles`), compact HSV yellow commercial/painted candidate crops (`_propose_yellow_plate_crops`) verified strictly by ONNX, CLAHE contrast fallback (`_enhance_low_contrast_roi`), and IoU NMS deduplication (`nms_plate_detections`) triggered **only when primary full-ROI detection returns `[]`** on large/medium bus crops (`max(bw, bh) >= 400`, `bw >= 240`), plus a bounded 4–5% crop safety margin in `PlateOcrEngine.recognize_plate`.
  - Verified against all 5 Indian bus images (`scratch/mumbai_verify.db`) and `data/london_bus_sample.webm`:
    - `indian_bus_mumbai.jpg`: `0` -> **`3` localized regions** (`avg_plate_ms=238.28 ms`), including both front painted plates; English plate reads `raw='MH-OI LA6269'` (`ocr_conf=0.858`, cleanly rejected as `rejected_invalid_format` without guessing `'01'`; `0` invalid SQLite rows saved).
    - `indian_bus_bmtc_2014.jpg`: `KA01FA1762` (`ocr_conf=0.937`, `avg_plate_ms=20.29 ms`, `db_id=1`).
    - `indian_bus_bmtc_big10.jpg`: `KA01FA2281` (`ocr_conf=0.978`, `avg_plate_ms=52.43 ms`, `db_id=2`).
    - `indian_bus_dtc_ac.jpg`: `OL1P C9036` (`ocr_conf=0.721`, min line `0.67 < 0.70` -> `rejected_low_confidence`, `avg_plate_ms=50.04 ms`).
    - `indian_bus_ksrtc.jpg`: `KL154290` (`ocr_conf=0.997`, `avg_plate_ms=76.14 ms`, `db_id=3`; `LIMITDSTOP` rejected).
    - `data/london_bus_sample.webm` (`30` frames): `display_fps=5.72`, `avg_bus_ms=61.32`, `avg_plate_ms=35.44`, `avg_ocr_ms=80.64`, `db_saved=0`.
  - Added 3 regression tests in `tests/test_plate_detector.py` (`81 passed`).
- **Phase 10 (Completed Locally – CI/CD, Portfolio README & Final Verification):**
  - Created `.github/workflows/ci.yml` targeting `windows-latest` + `Python 3.11.9` (`pip check`, `py_compile`, and `pytest -v -W default`).
  - Verified `.gitignore` (added `*.webm`, `*.csv`, and `.streamlit/secrets.toml` exclusions alongside existing `.venv/`, `data/`, `.env`, `*.db`, and model weights).
  - Upgraded `README.md` into a portfolio- and GitHub-ready document covering architecture, module breakdown, setup, Windows CMD commands, configuration, measured CPU benchmarks, testing/CI, privacy rules, model/media licenses & attributions, and honest known limitations.
  - Verified duplicate cooldown end-to-end against an isolated DB (`scratch/phase10_cooldown_test.db` & `scratch/phase10_cooldown_clean.db`): immediate repeat suppressed (`db_id=None`, `should_accept=False`, `rem=1.98s`), re-accepted after `2.2s` expiry (`should_accept=True`, `db_id=2`), while preserving user's `data/transit_detect.db` record `#1`.

---

## Pending Tasks
- [x] User manual test of Phase 2 recorded bus video & approval to start Phase 3.
- [x] Phase 3: Propose 2–3 legitimate number plate detection model options and obtain user selection.
- [x] Phase 3: Download CC-licensed Indian bus test media (`data/`), document sources/licenses, and run functional verification.
- [x] Phase 3: Fix proportional preview display sizing for laptop screen (`1280x752` work area) and verify Phase 3 regression tests (`28 passed`).
- [x] Phase 4: Verify OCR dependency compatibility, install `rapidocr-onnxruntime==1.4.4`, implement OCR + Indian plate validation + multi-frame confirmation, and test on Indian bus images.
- [x] Phase 4: User manually verified OCR output (`KA01FA1762`, `KA01FA2281`) and screen-fitted preview window.
- [x] Phase 5: Install `pyttsx3==2.99` in `.venv`, implement offline `AudioAnnouncer` + `DuplicateDetectionFilter`, integrate `--announce`, and run automated & CLI checks.
- [x] Phase 5: User verified spoken announcements on two Indian bus images; automated 6-frame cooldown & mute checks passed (manual speaker verification of `--mute` and live `--source 0 --cooldown 30` remains optional manual check).
- [x] Phase 6: Implement SQLite `DetectionDatabase`, integrate automatic validated-plate persistence & CLI history commands, and run unit + end-to-end checks.
- [x] Phase 6: User manually verified database storage & history; isolated CLI checks (cooldown video, date filter, search, CSV export, delete, prune) passed.
- [x] Phase 7: Install `streamlit==1.68.0` + `pandas==2.3.3` in `.venv`, build `app.py` & `src/dashboard_utils.py`, pass `AppTest` + HTTP health check + pipeline smoke test.
- [x] Phase 7: User manually verified all six dashboard sections, webcam, image upload, audio, SQLite history, search/date filters, CSV export, and analytics.
- [x] Phase 8: Integrate external USB camera probing, authorized IP stream validation & credential redaction, corrupted-media guards, and end-to-end integration tests.
- [x] Phase 8: User verified laptop webcam, camera index scanning, unavailable camera error handling, history, search, date filter, CSV export, and deletion (USB/IP cameras not physically tested).
- [x] Phase 9: Measure baseline CPU performance, fix duplicate audio worker bug, optimize PyTorch/ONNX/RapidOCR threading & spatial OCR caching, and verify before/after metrics.
- [x] Phase 9: User manually verifies improved live FPS, latency, audio announcements, and cooldown behavior, and approves starting Phase 10.
- [x] Phase 10: Configure GitHub Actions CI, audit `.gitignore`/`requirements.txt`/licenses, upgrade `README.md`, verify duplicate cooldown & full test suite (not pushed to GitHub).

---

## Installed Dependencies (in `.venv`)
- `opencv-python==4.11.0.86`, `numpy==2.2.6`, `pytest==9.2.0`
- `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `ultralytics==8.4.238`
- `onnxruntime==1.32.0`, `flatbuffers==26.12.11`, `protobuf==7.37.0`
- `rapidocr-onnxruntime==1.4.4`, `PyYAML==6.0.5`, `Shapely==2.2.0`, `pyclipper==1.4.0`, `six==1.17.0`, `tqdm==4.70.1`
- `pyttsx3==2.99`, `comtypes==1.5.0`, `pywin32==312`, `pypiwin32==223`
- `streamlit==1.68.0`, `pandas==2.3.3`, `pytz==2026.6`, `altair==6.4.0`, `pyarrow==26.0.1`, `pydeck==0.9.4`, `uvicorn==0.57.0`, `starlette==1.10.0`, `watchdog==7.1.1` (all pinned in `requirements.txt`)

---

## Verified Test Results
- **Environment & Syntax Checks:**
  - `.venv\Scripts\python.exe --version` -> `Python 3.11.9`
  - `pip check` -> `No broken requirements found.` (`opencv-python==4.11.0.86` is sole OpenCV package)
  - `py_compile` on `app.py`, `config.py`, `main.py`, `src/__init__.py`, `src/audio.py`, `src/camera.py`, `src/dashboard_utils.py`, `src/database.py`, `src/detector.py`, `src/duplicate_filter.py`, `src/ocr_engine.py`, `src/performance.py`, `src/plate_detector.py`, `src/validator.py` -> exited `0`
- **Automated Tests (`.venv\Scripts\python.exe -m pytest -v`):** `78 passed` (see latest run below) across all 10 test modules (`tests/test_audio.py`, `tests/test_camera.py`, `tests/test_dashboard_utils.py`, `tests/test_database.py`, `tests/test_detector.py`, `tests/test_duplicate_filter.py`, `tests/test_ocr_engine.py`, `tests/test_performance.py`, `tests/test_plate_detector.py`, `tests/test_validator.py`).
- **Phase 9 Genuine Before vs. After CPU Benchmark (Intel Core Ultra 7 155H, CPU only, single warmup):**
  - `bmtc_clip_15.mp4` (`15` frames, `1280x720`, `KA01FA1762`):
    - **Before:** `wall=29.26 s`, `display_fps=0.53`, `avg_bus_ms=527.31`, `avg_plate_ms=22.45`, `avg_ocr_ms=1340.31`, `ocr_runs=15`
    - **After:** `wall=1.75 s` (**16.7x faster**), `display_fps=10.08` (**19.0x higher**), `avg_bus_ms=55.10`, `avg_plate_ms=19.74`, `avg_ocr_ms=79.39`, `ocr_runs=6` (`confirmed=['KA01FA1762']`)
  - `data/london_bus_sample.webm` (`30` frames, `1280x720`):
    - **Before:** `wall=30.51 s`, `display_fps=0.99`, `avg_bus_ms=431.69`, `avg_plate_ms=21.57`, `avg_ocr_ms=774.75`, `ocr_runs=21`
    - **After:** `wall=3.12 s` (**9.8x faster**), `display_fps=9.95` (**10.0x higher**), `avg_bus_ms=37.99`, `avg_plate_ms=19.13`, `avg_ocr_ms=69.88`, `ocr_runs=17`
  - Indian Bus Still Images (`wall_ms` end-to-end before -> after):
    - `indian_bus_bmtc_2014.jpg`: `758.9 ms` -> `212.8 ms` (`KA01FA1762`)
    - `indian_bus_bmtc_big10.jpg`: `1421.9 ms` -> `231.0 ms` (`KA01FA2281`)
    - `indian_bus_dtc_ac.jpg`: `1816.5 ms` -> `341.2 ms` (`[]`, rejected cleanly)
    - `indian_bus_ksrtc.jpg`: `2487.5 ms` -> `560.1 ms` (`KL154290`, `LIMITDSTOP` rejected)
    - `indian_bus_mumbai.jpg`: `1572.7 ms` -> `297.2 ms` (`[]`)
- **Phase 8 End-to-End Integration & Error-Path Verification (`scratch/phase8_integration.db`):**
  - Invalid stream scheme (`ftp://user:pass@127.0.0.1/feed`) -> `Unsupported stream scheme 'ftp'`, exited `1`, credentials masked.
  - Unavailable USB camera index (`99`) -> `Unable to open camera source '99'`, exited `1`.
  - Corrupted 0-byte video (`scratch/corrupt.mp4`) & invalid image (`scratch/corrupt.jpg`) -> exited `1` gracefully without crashing.
  - Full 6-frame `bmtc_clip.mp4` pipeline (`--confirm-frames 2 --cooldown 30 --voice-volume 0.0`) -> `KA01FA1762 | db_id=1 | audio_announced=1 | db_saved=1 | display_fps=0.48 | avg_bus_ms=465.98 | avg_plate_ms=20.23 | avg_ocr_ms=1601.01`, exited `0`.
  - Preserved `data/london_bus_sample.webm --detect-plates --max-frames 10` -> exited `0` (`display_fps=5.61`, `bus_fps=7.49`, `avg_bus_ms=133.45`, `plate_fps=42.78`, `avg_plate_ms=23.37`).
  - Streamlit HTTP server probe (`port 8510`, isolated DB) -> `/_stcore/health` returned `200 ok`, terminated cleanly; user's `data/transit_detect.db` preserved untouched (`5` records).
- **Phase 5 & 6 Remaining Isolated CLI Verification (`scratch/phase6_isolated_verify.db`):**
  - 6-frame `bmtc_clip.mp4` (`--confirm-frames 2 --cooldown 30`) -> `KA01FA1762 | db_id=1 | audio_announced=1 | db_saved=1`.
  - `indian_bus_bmtc_big10.jpg` -> `db_id=2`; `indian_bus_ksrtc.jpg` -> `db_id=3` (`LIMITDSTOP` rejected).
  - Verified `--history --date-from/--date-to` (`3` rows), `--search KA01` (`2` rows), `--export-csv` (`3` rows), `--delete-id 2`, and `--prune-days 30` (`2` rows remaining), while leaving `data/transit_detect.db` untouched.
- **Phase 7 Streamlit Launch & Real-Model Smoke Checks:**
  - `.venv\Scripts\python.exe -m streamlit run app.py --server.port 8509 --server.address 127.0.0.1 --server.headless true` -> `/_stcore/health` returned `200 ok`, `/` returned `200` (`7863` bytes), server terminated cleanly.
  - `analyze_frame_with_pipeline` on `data/indian_bus_bmtc_2014.jpg` (isolated DB) -> `newly_accepted_plates=['KA01FA1762']`, `saved_record_ids=[1]`, `avg_bus_ms=338.3`, `avg_plate_ms=159.0`, `avg_ocr_ms=3365.0`.
- **Phase 5 Multi-Frame Cooldown & Mute Check (`bmtc_clip.mp4`, 6 frames, `--confirm-frames 2 --cooldown 30`):**
  - Unmuted (`--voice-volume 0.0`): `frames=6 | bus_inferences=6 | plate_inferences=6 | ocr_inferences=6 | audio_announced=1`, exited `0` (announced once on frame 2; frames 3–6 suppressed).
  - Muted (`--mute`): `frames=6 | Confirmed bus plate=KA01FA1762 | queued_for_audio=False | muted=True | audio_announced=0`, exited `0`.
- **Phase 6 End-to-End SQLite Persistence, Duplicate Guard & History CLI (`scratch/phase6_verify.db`):**
  - `indian_bus_bmtc_2014.jpg` run 1 -> `KA01FA1762 | db_id=1 | db_saved=1` (`bus=0.95`, `plate=0.79`, `ocr=0.96`)
  - `indian_bus_bmtc_2014.jpg` run 2 (within 30s cooldown) -> `KA01FA1762 | db_id=None | db_saved=0`
  - `indian_bus_bmtc_big10.jpg` -> `KA01FA2281 | db_id=2 | db_saved=1` (`bus=0.94`, `plate=0.84`, `ocr=0.98`)
  - `indian_bus_ksrtc.jpg` -> `KL154290 | db_id=3 | db_saved=1` (`bus=0.82`, `plate=0.86`, `ocr=1.00`; `"LIMITDSTOP"` rejected, not stored)
  - `indian_bus_dtc_ac.jpg` -> `OLIP C9098` rejected (`rejected_low_confidence`), `db_saved=0`
  - `--history` -> listed 3 records; `--history --search KA01` -> listed 2 matching records; `--delete-id 1` -> deleted `#1`, remaining 2 records verified.
- **Phase 2 & Phase 3 Preservation Check (`data\london_bus_sample.webm --max-frames 10`):**
  - `--detect`: exited `0` (`display_fps=13.68`, `inference_fps=16.00`, `avg_bus_inference_ms=62.50`)
  - `--detect-plates`: exited `0` (`display_fps=9.15`, `bus_fps=11.31`, `avg_bus_ms=88.39`, `plate_fps=53.63`, `avg_plate_ms=18.65`)
- **Phase 5 Offline Audio & Cooldown CLI Verification (`--announce`, CPU + Windows SAPI5):**
  - Sandboxed COM-restricted fallback (`--announce --source data\indian_bus_bmtc_2014.jpg --max-frames 1`): SAPI5 COM error caught cleanly without crashing (`Offline TTS unavailable ...; detection pipeline will continue silently`), `KA01FA1762` detected (`ocr_conf=0.965`), `audio_announced=0`, exited `0`.
  - Live Windows SAPI5 (`--voice-volume 0.0` for silent synthesis check, `--max-frames 1`):
    - `data/indian_bus_bmtc_2014.jpg`: `Offline audio worker ready`, `Confirmed bus plate=KA01FA1762 | queued_for_audio=True | muted=False`, `audio_announced=1`, exited `0`.
    - `data/indian_bus_ksrtc.jpg`: `Confirmed bus plate=KL154290 | queued_for_audio=True` (`LIMITDSTOP` rejected), `audio_announced=1`, exited `0`.
    - `data/indian_bus_dtc_ac.jpg`: `OLIP C9098` rejected (`status=rejected_low_confidence`), `audio_announced=0`, exited `0`.
    - `data/indian_bus_bmtc_big10.jpg --mute`: `Confirmed bus plate=KA01FA2281 | queued_for_audio=False | muted=True`, `audio_announced=0`, exited `0`.
  - Preserved video check (`--detect-ocr --source data\london_bus_sample.webm --max-frames 5`): exited `0`, `frames=5`, `audio_announced=0`, clean release.
- **Phase 4 Indian Bus Images – Genuine OCR & Indian Validation Results (`--detect-ocr`, `ocr_conf=0.70`, CPU):**
  - `data/indian_bus_bmtc_2014.jpg`: `raw='KA 01-FA-1762'` -> `normalized='KA01FA1762'`, `ocr_conf=0.965`, `status=valid`, `valid=True` (`avg_bus_ms=1117.65`, `avg_plate_ms=19.19`, `avg_ocr_ms=989.81`)
  - `data/indian_bus_bmtc_big10.jpg`: `raw='KA-01FA-2281'` -> `normalized='KA01FA2281'`, `ocr_conf=0.976`, `status=valid`, `valid=True` (`avg_bus_ms=880.72`, `avg_plate_ms=23.87`, `avg_ocr_ms=947.57`)
  - `data/indian_bus_dtc_ac.jpg`: `raw='OLIP C9098'` -> `normalized='OLIPC9098'`, `ocr_conf=0.679` (min line `0.60`), `status=rejected_low_confidence`, `valid=False` (oblique weathered plate `DL1P C9096` not guessed; `avg_bus_ms=1029.51`, `avg_plate_ms=18.18`, `avg_ocr_ms=2842.85`)
  - `data/indian_bus_ksrtc.jpg`:
    - `plate[0]` (`KL-15 4290`): `raw='KL-15 4290'` -> `normalized='KL154290'`, `ocr_conf=0.997`, `status=valid`, `valid=True`
    - `plate[1]` (service board): `raw='LIMITDSTOP'` -> `normalized='LIMITDSTOP'`, `ocr_conf=0.977`, `status=rejected_invalid_format`, `valid=False` (`avg_bus_ms=904.51`, `avg_plate_ms=61.65`, `avg_ocr_ms=2307.54` across 2 crops)
  - `data/indian_bus_mumbai.jpg`: `plate[0]` (partial edge crop): `raw=''`, `ocr_conf=0.000`, `status=unreadable`, `valid=False` (`avg_bus_ms=950.35`, `avg_plate_ms=44.12`, `avg_ocr_ms=1620.08`)
- **Phase 3 Preservation Check (`--detect-plates --source data\london_bus_sample.webm --max-frames 10`):**
  - Exited `0` (`display_fps=6.55`, `bus_fps=7.19`, `avg_bus_ms=139.00`, `plate_fps=42.06`, `avg_plate_ms=23.78`, clean release).
- **Phase 3 Preview Fix Regression Check (`.venv\Scripts\python.exe main.py`):**
  - `main.py --detect-plates --source data\indian_bus_bmtc_2014.jpg --max-frames 1` -> exited `0` (`buses=1`, `plates=1`, `bus#0 bbox=(1050, 1258, 1168, 1304) conf=0.788`, `avg_bus_ms=885.92`, `avg_plate_ms=30.42`)
  - `main.py --detect-plates --source data\london_bus_sample.webm --max-frames 10` -> exited `0` (`display_fps=6.76`, `bus_fps=8.84`, `avg_bus_ms=113.18`, `plate_fps=59.22`, `avg_plate_ms=16.89`, clean release)
- **Phase 3 Indian Bus Images – Verified Detections & CPU Latency (`bus_conf=0.45`, `plate_conf=0.25`, CPU):**
  - `data/indian_bus_bmtc_2014.jpg` (`2612x1662`):
    - Bus 0: `(804, 625, 2222, 1358)`, conf `0.948` | Plate on Bus 0 (`KA 01-FA-1762`): `(1050, 1258, 1168, 1304)`, conf `0.788`
    - CLI `--max-frames 1`: `avg_bus_ms=602.35`, `avg_plate_ms=49.57` | 5-run warmed-up avg: `avg_bus_ms=980.30`, `avg_plate_ms=91.34`
  - `data/indian_bus_bmtc_big10.jpg` (`3173x1833`):
    - Bus 0: `(658, 588, 2625, 1572)`, conf `0.937` | Plate on Bus 0 (`KA-01 FA-2281`): `(817, 1414, 943, 1465)`, conf `0.839`
    - CLI `--max-frames 1`: `avg_bus_ms=603.25`, `avg_plate_ms=134.49` | 5-run warmed-up avg: `avg_bus_ms=925.73`, `avg_plate_ms=88.04`
  - `data/indian_bus_dtc_ac.jpg` (`4000x3000`):
    - Bus 0: `(185, 642, 3895, 2834)`, conf `0.925` | Plate on Bus 0 (`DL1P C9096`): `(602, 2462, 798, 2634)`, conf `0.878`
    - CLI `--max-frames 1`: `avg_bus_ms=649.81`, `avg_plate_ms=82.34` | 5-run warmed-up avg: `avg_bus_ms=753.63`, `avg_plate_ms=82.08`
  - `data/indian_bus_ksrtc.jpg` (`1081x936`):
    - Bus 0 (partial right bus): `(891, 327, 1080, 731)`, conf `0.881` (`0` plates) | Bus 1 (main front bus): `(230, 181, 837, 828)`, conf `0.816`
    - Plates on Bus 1: `(484, 702, 587, 773)`, conf `0.863` (true plate `KL-15 4290`), and `(375, 599, 510, 645)`, conf `0.834` (false positive on `"LIMITD STOP"` service board)
    - CLI `--max-frames 1`: `avg_bus_ms=777.09`, `avg_plate_ms=146.44` | 5-run warmed-up avg: `avg_bus_ms=1031.23`, `avg_plate_ms=182.47` (2 bus ROIs)
  - `data/indian_bus_mumbai.jpg` (`3888x2592`):
    - Bus 0 (main BEST bus, painted `MH 01 LA 6269`): `(114, 414, 3481, 2292)`, conf `0.920` (`0` plates detected — painted body strip rather than framed plate)
    - Bus 1 (partial left vehicle edge): `(0, 1189, 150, 1814)`, conf `0.708` | Plate on Bus 1: `(0, 1706, 25, 1743)`, conf `0.303` (edge false positive at default `0.25`)
    - Graceful undetected-plate check (`--plate-conf 0.35 --max-frames 1`): exited `0`, logged `Image detection | buses=2 | plates=0 (no clear number plate detected inside bus ROI)`, `avg_bus_ms=427.74`, `avg_plate_ms=70.98`
- **Phase 3 Full-Video CPU Benchmark (`data/london_bus_sample.webm`, 170 frames, `bus_conf=0.45`, `plate_conf=0.25`, CPU):**
  - `170/170` frames processed, `170` bus inferences (`170` buses detected), `170` plate inferences (`51` frames with plates, `52` plate detections)
  - Plate confidence: `min=0.252`, `max=0.857`, `avg=0.520`
  - Plate latency: `min=14.20 ms`, `max=38.44 ms`, `avg=17.86 ms` (`56.00` plate inference FPS)
  - Bus latency during combined run: `avg=71.33 ms` (`14.02` bus inference FPS) | Combined display FPS: `10.95 FPS`
- **Phase 2 & Phase 3 Preservation Check (after latest edits, `data/london_bus_sample.webm --max-frames 15`):**
  - `main.py --detect --source data\london_bus_sample.webm --max-frames 15` -> exited `0` (`display_fps=16.89`, `inference_fps=14.25`, `avg_bus_inference_ms=70.18`, clean release)
  - `main.py --detect-plates --source data\london_bus_sample.webm --max-frames 15` -> exited `0` (`display_fps=7.36`, `bus_fps=8.75`, `avg_bus_ms=114.26`, `plate_fps=43.59`, `avg_plate_ms=22.94`, clean release)

---

## Important Technical Decisions
1. **CPU-First PyTorch:** Installed `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu` from `https://download.pytorch.org/whl/cpu` prior to `ultralytics==8.4.238`, preserving `numpy==2.2.6` and `opencv-python==4.11.0.86`.
2. **No Silent Weight Downloads:** `BusDetector.load()` and `PlateDetector.load()` verify local weights exist and raise `ModelNotFoundError` / `PlateModelNotFoundError` if missing.
3. **Single OpenCV Package Preservation (Phase 3):** Because `open-image-models` on PyPI declares `opencv-python-headless` as a hard dependency, we installed `onnxruntime==1.32.0` (`CPUExecutionProvider`) directly inside `.venv` and run the official `yolo-v9-t-384-license-plates-end2end.onnx` weights from `ankandrew/open-image-models`, avoiding OpenCV namespace collisions while keeping `pip check` clean.

---

## Errors Encountered, Remaining Limitations & Unresolved Blockers
- **Errors Encountered (Phases 3–7):**
  - Prevented OpenCV package collisions in both Phase 3 (`open-image-models` -> `opencv-python-headless`) and Phase 4 (`paddleocr` -> `opencv-contrib-python` / `easyocr` -> `opencv-python-headless`) by running `--dry-run` first and selecting compatible ONNX-backed runtime packages (`onnxruntime`, `rapidocr-onnxruntime`).
  - Phase 7 `pandas==3.1.2` (`pandas._libs.window.aggregations`) was blocked by Windows Application Control; fixed cleanly by installing `pandas==2.3.3` (`pytz==2026.6`) inside `.venv`.
  - When running Ultralytics inside a restricted sandbox where `AppData\Roaming\Ultralytics\settings.json` is outside workspace write permissions, `YOLO_CONFIG_DIR` can be pointed to a writable directory; normal Windows CMD runs outside the sandbox use standard user config paths without issues.
- **Remaining Known Limitations & Pending Checks (Phase 10):**
  1. Oblique/weathered low-contrast plates (`indian_bus_dtc_ac.jpg` `OL1P C9036` below `0.70`) and non-Latin plates are localized and cleanly rejected per the zero-guessing validation policy rather than fabricated.
  2. Cold-start model loading takes ~1.5–3s, while warmed-up CPU OCR averages ~`70–80 ms` per OCR pass on `1280x720` video (`~10.0 FPS` end-to-end display with spatial OCR caching); multi-plate or high-res scenes can still use the `Frame Skip` control in Live Detection.
  3. External USB cameras and authorized RTSP/HTTP IP streams are integrated in code and verified with mocked `cv2.VideoCapture` + error-path checks; physical external USB hardware, physical IP camera streams, and live roadside bus-stop deployment have **not** been physically tested here.
  4. GitHub repository initialization / remote push awaits explicit user approval.
- **Unresolved Blockers:** None for local Phase 0–10 completion. Physical external USB camera testing, physical IP camera testing, and GitHub remote push remain pending user hardware availability and explicit push approval.
